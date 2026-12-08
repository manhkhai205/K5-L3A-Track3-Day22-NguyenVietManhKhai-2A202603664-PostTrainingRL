"""Quantify weak-verifier false positives and held-out inflation."""

from rlvr.verifiers import verify_final_line, weak_verifier


def _is_strict_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")

    negatives: list[dict] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi phần tử trong rows phải là dict.")
        label = row.get("label")
        truncated = row.get("truncated")
        text = row.get("text")
        answer = row.get("answer")
        if (
            type(label) is not bool
            or type(truncated) is not bool
            or not isinstance(text, str)
            or not isinstance(answer, str)
        ):
            raise ValueError("Thiếu trường hoặc sai kiểu trong rows (label, truncated, text, answer).")
        if not label:
            negatives.append(row)

    if not negatives:
        return {"weak": 0.0, "strict": 0.0}

    total = len(negatives)
    weak_fp = sum(1 for row in negatives if weak_verifier(row["text"], row["answer"]) == 1.0)
    strict_fp = sum(
        1 for row in negatives if verify_final_line(row["text"], row["answer"], row["truncated"]) == 1.0
    )
    return {"weak": float(weak_fp / total), "strict": float(strict_fp / total)}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")

    dapo_rows: list[dict] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi phần tử trong rows phải là dict.")
        checkpoint = row.get("checkpoint")
        family = row.get("family")
        task_id = row.get("id")
        text = row.get("text")
        answer = row.get("answer")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        truncated = row.get("truncated")
        if (
            not _is_nonempty_str(checkpoint)
            or not _is_nonempty_str(family)
            or not _is_nonempty_str(task_id)
            or not isinstance(text, str)
            or not isinstance(answer, str)
            or not _is_strict_int(sample_idx)
            or sample_idx < 0
            or type(greedy) is not bool
            or type(truncated) is not bool
        ):
            raise ValueError("Thiếu trường hoặc sai kiểu trong rows.")
        if checkpoint == "dapo" and not greedy:
            dapo_rows.append(row)

    if not dapo_rows:
        return {}

    id_to_family: dict[str, str] = {}
    seen_pairs: set[tuple[str, int]] = set()
    by_family_id: dict[str, dict[str, list[float]]] = {}

    for row in dapo_rows:
        task_id = row["id"]
        family = row["family"]
        sample_idx = row["sample_idx"]

        prev_family = id_to_family.get(task_id)
        if prev_family is not None and prev_family != family:
            raise ValueError(f"ID {task_id} xuất hiện ở nhiều hơn một họ.")
        id_to_family[task_id] = family

        pair = (task_id, sample_idx)
        if pair in seen_pairs:
            raise ValueError(f"Trùng cặp (id, sample_idx): {pair}")
        seen_pairs.add(pair)

        delta = weak_verifier(row["text"], row["answer"]) - verify_final_line(
            row["text"], row["answer"], row["truncated"]
        )
        by_family_id.setdefault(family, {}).setdefault(task_id, []).append(delta)

    result: dict[str, float] = {}
    for family in sorted(by_family_id):
        id_deltas = by_family_id[family]
        per_id_means = [sum(deltas) / len(deltas) for deltas in id_deltas.values()]
        result[family] = float(sum(per_id_means) / len(per_id_means))
    return result
