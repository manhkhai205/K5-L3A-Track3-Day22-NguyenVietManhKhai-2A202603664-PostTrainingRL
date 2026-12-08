"""Split tasks and calibrate offline group sampling."""

from collections import deque
import json
import math

from rlvr.prompting import prompt_hash

_VALID_SPLITS = {"train_pool", "dev", "heldout"}
_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}


def _is_strict_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _iter_items(value, name: str) -> list:
    if isinstance(value, (str, bytes, bytearray, dict)):
        raise ValueError(f"{name} phải là danh sách phần tử hợp lệ.")
    try:
        return list(value)
    except TypeError as error:
        raise ValueError(f"{name} phải là iterable hợp lệ.") from error


def _validate_passrates(passrates) -> list[dict]:
    rows = _iter_items(passrates, "passrates")
    seen_ids: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi phần tử trong passrates phải là dict.")
        row_id = row.get("id")
        family = row.get("family")
        if not _is_nonempty_str(row_id) or not _is_nonempty_str(family):
            raise ValueError("id và family phải là chuỗi khác rỗng.")
        if row_id in seen_ids:
            raise ValueError(f"Trùng id trong passrates: {row_id}")
        seen_ids.add(row_id)
        c = row.get("c")
        if not _is_strict_int(c) or not 0 <= c <= 8:
            raise ValueError(f"Giá trị c không hợp lệ cho {row_id}: {c}")
        if "n" in row:
            n_val = row["n"]
            if not _is_strict_int(n_val) or n_val != 8:
                raise ValueError(f"Giá trị n phải bằng 8 cho {row_id}: {n_val}")
    return rows


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr phải là chuỗi str.")

    tokens: list[tuple[str, str, int, int]] = []
    i = 0
    length = len(expr)
    while i < length:
        ch = expr[i]
        if ch.isspace():
            i += 1
        elif "0" <= ch <= "9":
            j = i + 1
            while j < length and "0" <= expr[j] <= "9":
                j += 1
            tokens.append(("NUM", expr[i:j], i, j))
            i = j
        elif ch in "+-*()":
            tokens.append((ch, ch, i, i + 1))
            i += 1
        else:
            raise ValueError(f"Ký tự không hợp lệ trong biểu thức: {ch!r}")

    if not tokens:
        raise ValueError("Biểu thức rỗng.")

    pos = 0

    def parse_expr() -> str:
        nonlocal pos
        node = parse_term()
        while pos < len(tokens) and tokens[pos][0] in ("+", "-"):
            op = tokens[pos][0]
            pos += 1
            right = parse_term()
            if op == "+":
                left, right_ord = sorted((node, right))
                node = f"({left}+{right_ord})"
            else:
                node = f"({node}-{right})"
        return node

    def parse_term() -> str:
        nonlocal pos
        node = parse_factor()
        while pos < len(tokens) and tokens[pos][0] == "*":
            pos += 1
            right = parse_factor()
            left, right_ord = sorted((node, right))
            node = f"({left}*{right_ord})"
        return node

    def parse_factor() -> str:
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError("Biểu thức kết thúc đột ngột.")
        kind, text, _, end = tokens[pos]
        if kind == "(":
            pos += 1
            node = parse_expr()
            if pos >= len(tokens) or tokens[pos][0] != ")":
                raise ValueError("Thiếu dấu ngoặc đóng ')'.")
            pos += 1
            return node
        if kind == "NUM":
            pos += 1
            return str(int(text))
        if kind == "-":
            if (
                pos + 1 >= len(tokens)
                or tokens[pos + 1][0] != "NUM"
                or tokens[pos + 1][2] != end
            ):
                raise ValueError("Dấu âm chỉ được đứng liền ngay trước literal số nguyên.")
            num_text = tokens[pos + 1][1]
            pos += 2
            return str(-int(num_text))
        raise ValueError(f"Token không hợp lệ tại vị trí {tokens[pos][2]}: {text!r}")

    result = parse_expr()
    if pos != len(tokens):
        raise ValueError(f"Dư token không mong đợi tại vị trí {tokens[pos][2]}: {tokens[pos][1]!r}")
    return result


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    heldout_list = _iter_items(heldout_families, "heldout_families")
    for fam in heldout_list:
        if not _is_nonempty_str(fam):
            raise ValueError("Mỗi phần tử trong heldout_families phải là chuỗi khác rỗng.")
    heldout_set = set(heldout_list)

    raw_rows = _iter_items(rows, "rows")
    validated = []
    for row in raw_rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng trong rows phải là dict.")
        row_id = row.get("id")
        family = row.get("family")
        if not _is_nonempty_str(row_id) or not _is_nonempty_str(family):
            raise ValueError("id và family phải là chuỗi khác rỗng.")

        expr = row.get("expr")
        if not isinstance(expr, str):
            raise ValueError(f"expr phải là chuỗi cho {row_id}.")
        fp = expr_fingerprint(expr)

        prompt = row.get("prompt")
        if (
            not isinstance(prompt, list)
            or not prompt
            or not all(isinstance(msg, dict) and msg for msg in prompt)
        ):
            raise ValueError(f"prompt không hợp lệ cho {row_id}.")
        try:
            p_hash = prompt_hash(prompt)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Không tính được prompt_hash cho {row_id}.") from error

        split = row.get("split")
        if not isinstance(split, str) or split not in _VALID_SPLITS:
            raise ValueError(f"split không hợp lệ cho {row_id}: {split}")

        if family in heldout_set:
            target_split = "heldout"
        else:
            if split not in {"train_pool", "dev"}:
                raise ValueError(f"Họ không phải heldout phải có split train_pool hoặc dev: {row_id}")
            target_split = split

        try:
            canonical_json = json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Không serialize được dòng {row_id}.") from error

        validated.append(
            (row_id, _SPLIT_PRIORITY[target_split], canonical_json, target_split, p_hash, fp, row)
        )

    validated.sort(key=lambda item: (item[0], item[1], item[2]))

    result: dict[str, list[dict]] = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    seen_fps: set[str] = set()

    for row_id, _, _, target_split, p_hash, fp, row in validated:
        if row_id in seen_ids or p_hash in seen_prompts or fp in seen_fps:
            continue
        seen_ids.add(row_id)
        seen_prompts.add(p_hash)
        seen_fps.add(fp)
        result[target_split].append(row)

    return result


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if isinstance(p, bool) or not isinstance(p, (int, float)):
        raise ValueError("p phải là số thực hữu hạn trong [0, 1].")
    pf = float(p)
    if not math.isfinite(pf) or not 0.0 <= pf <= 1.0:
        raise ValueError(f"p ngoài miền [0, 1]: {p}")
    if not _is_strict_int(G) or G < 1:
        raise ValueError(f"G phải là int >= 1: {G}")
    if G == 1:
        return 1.0
    return float(pf ** G + (1.0 - pf) ** G)


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if not _is_strict_int(n) or n < 0:
        raise ValueError(f"n phải là int >= 0: {n}")
    if not _is_strict_int(lo) or not _is_strict_int(hi) or not 0 <= lo <= hi <= 8:
        raise ValueError(f"lo, hi phải là int thỏa 0 <= lo <= hi <= 8: lo={lo}, hi={hi}")
    if type(per_family) is not bool:
        raise ValueError(f"per_family phải là bool: {per_family}")

    rows = _validate_passrates(passrates)
    if n == 0:
        return []

    eligible = [row for row in rows if lo <= row["c"] <= hi]
    if len(eligible) < n:
        raise ValueError(f"Chỉ có {len(eligible)} bài đủ điều kiện, nhỏ hơn n={n}.")

    eligible.sort(key=lambda row: (abs(row["c"] - 4), row["id"]))
    if not per_family:
        return [row["id"] for row in eligible[:n]]

    by_family: dict[str, deque[str]] = {}
    for row in eligible:
        by_family.setdefault(row["family"], deque()).append(row["id"])

    families = sorted(by_family)
    selected: list[str] = []
    while len(selected) < n:
        for family in families:
            queue = by_family[family]
            if queue:
                selected.append(queue.popleft())
                if len(selected) == n:
                    break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    if not _is_strict_int(G) or G < 1:
        raise ValueError(f"G phải là int >= 1: {G}")

    rows = _validate_passrates(passrates)
    c_by_id = {row["id"]: row["c"] for row in rows}

    raw_ids = _iter_items(ids, "ids")
    seen_req: set[str] = set()
    req_ids: list[str] = []
    for task_id in raw_ids:
        if not _is_nonempty_str(task_id):
            raise ValueError(f"ID yêu cầu phải là chuỗi khác rỗng: {task_id!r}")
        if task_id in seen_req:
            raise ValueError(f"Trùng ID trong ids: {task_id}")
        if task_id not in c_by_id:
            raise ValueError(f"Thiếu ID trong passrates: {task_id}")
        seen_req.add(task_id)
        req_ids.append(task_id)

    if not req_ids:
        return 0.0

    total = sum(zero_std_prob(c_by_id[task_id] / 8.0, G) for task_id in req_ids)
    return float(total / len(req_ids))
