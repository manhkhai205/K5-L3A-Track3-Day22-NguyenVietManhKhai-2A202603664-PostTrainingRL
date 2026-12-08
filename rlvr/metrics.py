"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _is_strict_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _to_finite_float(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} phải là số thực hữu hạn: {value!r}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} phải là số hữu hạn: {value!r}")
    return val


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_strict_int(n) and _is_strict_int(c) and _is_strict_int(k)):
        raise ValueError(f"n, c, k phải là int: n={n!r}, c={c!r}, k={k!r}")
    if not (1 <= k <= n) or not (0 <= c <= n):
        raise ValueError(f"Miền không hợp lệ: n={n}, c={c}, k={k}")
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not (isinstance(a, dict) and isinstance(b, dict) and isinstance(families, dict)):
        raise ValueError("a, b, families phải là dict.")
    if not a or a.keys() != b.keys() or a.keys() != families.keys():
        raise ValueError("a, b, families phải khác rỗng và có cùng tập ID.")
    if not _is_strict_int(iters) or iters < 1:
        raise ValueError(f"iters phải là int dương: {iters!r}")
    if not _is_strict_int(seed):
        raise ValueError(f"seed phải là int: {seed!r}")

    by_family: dict[str, list[tuple[str, float]]] = {}
    all_deltas: list[float] = []
    for task_id in a:
        if not _is_nonempty_str(task_id):
            raise ValueError(f"ID phải là chuỗi khác rỗng: {task_id!r}")
        fam = families[task_id]
        if not _is_nonempty_str(fam):
            raise ValueError(f"Tên họ phải là chuỗi khác rỗng cho {task_id}: {fam!r}")
        va = _to_finite_float(a[task_id], f"a[{task_id}]")
        vb = _to_finite_float(b[task_id], f"b[{task_id}]")
        delta = va - vb
        all_deltas.append(delta)
        by_family.setdefault(fam, []).append((task_id, delta))

    family_deltas: list[list[float]] = []
    for fam in sorted(by_family):
        entries = sorted(by_family[fam], key=lambda item: item[0])
        family_deltas.append([delta for _, delta in entries])

    total_n = len(all_deltas)
    point = sum(all_deltas) / total_n

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        total = 0.0
        for group in family_deltas:
            m = len(group)
            for _ in range(m):
                total += group[rng.randrange(m)]
        boot_means.append(total / total_n)

    boot_means.sort()
    lo_idx = max(0, math.ceil(0.025 * iters) - 1)
    hi_idx = min(iters - 1, math.ceil(0.975 * iters) - 1)
    return (float(point), float(boot_means[lo_idx]), float(boot_means[hi_idx]))


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if isinstance(k_list, (str, bytes, bytearray, dict)):
        raise ValueError("k_list phải là dãy các số nguyên dương.")
    try:
        ks = list(k_list)
    except TypeError as error:
        raise ValueError("k_list phải lặp được.") from error
    if not ks or any(not _is_strict_int(k) or k < 1 for k in ks) or len(set(ks)) != len(ks):
        raise ValueError(f"k_list phải chứa các int dương duy nhất: {k_list!r}")

    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    if not rows:
        return {}

    grouped: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi phần tử trong rows phải là dict.")
        checkpoint = row.get("checkpoint")
        family = row.get("family")
        task_id = row.get("id")
        if not (_is_nonempty_str(checkpoint) and _is_nonempty_str(family) and _is_nonempty_str(task_id)):
            raise ValueError("checkpoint, family, id phải là chuỗi khác rỗng.")
        sample_idx = row.get("sample_idx")
        length = row.get("length")
        if not _is_strict_int(sample_idx) or sample_idx < 0:
            raise ValueError(f"sample_idx không hợp lệ: {sample_idx!r}")
        if not _is_strict_int(length) or length < 0:
            raise ValueError(f"length không hợp lệ: {length!r}")
        for flag in ("greedy", "formatted", "truncated"):
            if type(row.get(flag)) is not bool:
                raise ValueError(f"{flag} phải là bool cho {checkpoint}/{task_id}.")
        correct = row.get("correct")
        if not _is_strict_int(correct) or correct not in (0, 1):
            raise ValueError(f"correct phải là int 0 hoặc 1: {correct!r}")
        grouped.setdefault((checkpoint, task_id), []).append(row)

    by_checkpoint: dict[str, list[tuple[str, list[dict], dict]]] = {}
    for (checkpoint, task_id), entries in grouped.items():
        families_seen = {r["family"] for r in entries}
        if len(families_seen) != 1:
            raise ValueError(f"Cặp ({checkpoint}, {task_id}) có nhiều hơn một họ.")
        sample_indices = [r["sample_idx"] for r in entries]
        if len(set(sample_indices)) != len(sample_indices):
            raise ValueError(f"Trùng sample_idx trong ({checkpoint}, {task_id}).")
        sampled = [r for r in entries if not r["greedy"]]
        greedies = [r for r in entries if r["greedy"]]
        if not sampled or len(greedies) != 1:
            raise ValueError(f"Cặp ({checkpoint}, {task_id}) cần >= 1 mẫu thường và đúng 1 mẫu greedy.")
        if any(k > len(sampled) for k in ks):
            raise ValueError(f"k vượt quá số mẫu thường trong ({checkpoint}, {task_id}).")
        family = entries[0]["family"]
        by_checkpoint.setdefault(checkpoint, []).append((family, sampled, greedies[0]))

    def _aggregate_group(task_entries: list[tuple[str, list[dict], dict]]) -> dict:
        n_tasks = len(task_entries)
        metrics: dict[str, float] = {}
        for k in ks:
            metrics[f"pass_at_{k}"] = float(
                sum(pass_at_k(len(sampled), sum(r["correct"] for r in sampled), k)
                    for _, sampled, _ in task_entries) / n_tasks
            )
        metrics["greedy_accuracy"] = float(
            sum(greedy_row["correct"] for _, _, greedy_row in task_entries) / n_tasks
        )
        all_rows = [r for _, sampled, greedy_row in task_entries for r in (*sampled, greedy_row)]
        n_all = len(all_rows)
        metrics["format_rate"] = float(sum(1 for r in all_rows if r["formatted"]) / n_all)
        metrics["truncation_rate"] = float(sum(1 for r in all_rows if r["truncated"]) / n_all)
        metrics["mean_length"] = float(sum(r["length"] for r in all_rows) / n_all)
        return metrics

    summaries: dict[str, dict] = {}
    for checkpoint in sorted(by_checkpoint):
        cp_entries = by_checkpoint[checkpoint]
        cp_summary = _aggregate_group(cp_entries)
        by_fam: dict[str, list[tuple[str, list[dict], dict]]] = {}
        for entry in cp_entries:
            by_fam.setdefault(entry[0], []).append(entry)
        cp_summary["by_family"] = {
            fam: _aggregate_group(by_fam[fam]) for fam in sorted(by_fam)
        }
        summaries[checkpoint] = cp_summary

    return summaries
