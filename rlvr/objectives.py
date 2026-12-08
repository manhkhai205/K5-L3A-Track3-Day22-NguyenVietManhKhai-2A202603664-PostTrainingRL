"""Scalar exercises for grouped policy objectives."""

import math


def _is_strict_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _to_finite_float(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} phải là số thực hữu hạn: {value!r}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} phải là số hữu hạn: {value!r}")
    return val


def _sample_std(values: list[float]) -> float:
    n = len(values)
    if n <= 1:
        return 0.0
    mean_v = sum(values) / n
    variance = sum((x - mean_v) ** 2 for x in values) / (n - 1)
    return math.sqrt(variance)


def group_advantages(rewards: list[float], G: int, scale: str = "group",
                     eps: float = 1e-4) -> tuple[list[float], float]:
    """Trả (advantage theo thứ tự, tỷ lệ nhóm zero-std), xem slide 54–57.

    rewards là list số hữu hạn, G là int dương, độ dài là bội của G,
    eps hữu hạn và không âm. Không nhận bool cho tham số số. Ngoài miền
    hoặc scale khác group, batch, none gây ValueError. List rỗng trả
    ([], 0.0). Chia nhóm liên tiếp, luôn trừ trung bình từng nhóm.
    scale=group chia cho std mẫu của nhóm + eps, scale=batch chia cho std
    mẫu của toàn batch + eps, scale=none chỉ trừ trung bình. Std mẫu (sample
    std) chia cho N - 1; nhóm một phần tử có std = 0. Nếu mẫu số bằng 0 thì
    advantage là 0. Đếm nhóm zero-std khi std <= 1e-8 (khớp log của TRL):
    scale=group và none dùng std của nhóm, scale=batch dùng std batch cho
    mọi nhóm. Ngưỡng 1e-8 chỉ dùng để đếm, không thay mẫu số std + eps.
    Ví dụ [1, 0, 0, 1] với G=4 cho ±0.865875430 và tỷ lệ zero-std 0.0.
    """
    if not isinstance(rewards, list):
        raise ValueError("rewards phải là list.")
    vals = [_to_finite_float(r, "reward") for r in rewards]
    if not _is_strict_int(G) or G < 1:
        raise ValueError(f"G phải là int dương: {G!r}")
    if not isinstance(scale, str) or scale not in {"group", "batch", "none"}:
        raise ValueError(f"scale phải thuộc {{'group', 'batch', 'none'}}: {scale!r}")
    eps_f = _to_finite_float(eps, "eps")
    if eps_f < 0.0:
        raise ValueError(f"eps phải không âm: {eps!r}")
    if len(vals) % G != 0:
        raise ValueError("Độ dài rewards phải là bội của G.")
    if not vals:
        return ([], 0.0)

    num_groups = len(vals) // G
    batch_std = _sample_std(vals) if scale == "batch" else 0.0
    advantages: list[float] = []
    zero_std_groups = 0

    for start in range(0, len(vals), G):
        chunk = vals[start:start + G]
        mean_g = sum(chunk) / G
        std_g = _sample_std(chunk)
        tracked_std = batch_std if scale == "batch" else std_g
        if tracked_std <= 1e-8:
            zero_std_groups += 1

        if scale == "group":
            denom = std_g + eps_f
        elif scale == "batch":
            denom = batch_std + eps_f
        else:
            denom = 1.0

        if denom == 0.0:
            advantages.extend([0.0] * G)
        else:
            advantages.extend(float((r - mean_g) / denom) for r in chunk)

    return (advantages, float(zero_std_groups / num_groups))


def clipped_token_loss(ratio: float, adv: float, eps_low: float = 0.2,
                       eps_high: float | None = None) -> float:
    """Trả surrogate loss (một số thực) của một token, xem slide 43–44 và 61.

    ratio là số hữu hạn không âm, adv hữu hạn có thể âm. Hai epsilon
    hữu hạn không âm, eps_high=None dùng eps_low. Ngoài miền hoặc bool
    gây ValueError. Clip ratio vào [1 - eps_low, 1 + eps_high], tính cả
    ratio * adv và clipped_ratio * adv, lấy min rồi đổi dấu. Ví dụ ratio=1.25,
    adv=1 với biên mặc định cho -1.2. Ratio=0.75, adv=-1 cho 0.8.
    """
    r = _to_finite_float(ratio, "ratio")
    if r < 0.0:
        raise ValueError(f"ratio phải không âm: {ratio!r}")
    a = _to_finite_float(adv, "adv")
    el = _to_finite_float(eps_low, "eps_low")
    if el < 0.0:
        raise ValueError(f"eps_low phải không âm: {eps_low!r}")
    eh = el if eps_high is None else _to_finite_float(eps_high, "eps_high")
    if eh < 0.0:
        raise ValueError(f"eps_high phải không âm: {eps_high!r}")

    clipped = min(max(r, 1.0 - el), 1.0 + eh)
    loss = -min(r * a, clipped * a)
    return 0.0 if loss == 0.0 else float(loss)


def aggregate_loss(per_token: list[list[float]], mask: list[list[int]], loss_type: str) -> float:
    """Trả loss gộp trên một batch, xem slide 56 và 63.

    Hai list lồng nhau phải trùng kích thước theo từng hàng, token loss
    là số hữu hạn và mask là int 0 hoặc 1. Dữ liệu sai hoặc loss_type
    ngoài grpo và dapo gây ValueError. Chỉ lấy token mask=1.
    grpo lấy trung bình token được giữ của từng completion rồi trung
    bình đều các completion, kể cả completion rỗng hoặc toàn mask 0
    có giá trị 0. dapo chia tổng loss được giữ cho tổng số token được
    giữ, hoặc trả 0.0 nếu mẫu số bằng 0. Hai list rỗng trả 0.0.
    Ví dụ [[-1],[1,1,1]] với toàn mask 1 cho GRPO 0.0 và DAPO 0.5.
    """
    if not isinstance(loss_type, str) or loss_type not in {"grpo", "dapo"}:
        raise ValueError(f"loss_type phải là 'grpo' hoặc 'dapo': {loss_type!r}")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token và mask phải là list cùng độ dài.")

    validated_rows: list[list[float]] = []
    for row_loss, row_mask in zip(per_token, mask):
        if not isinstance(row_loss, list) or not isinstance(row_mask, list) or len(row_loss) != len(row_mask):
            raise ValueError("Mỗi hàng của per_token và mask phải là list cùng độ dài.")
        kept: list[float] = []
        for token_val, m in zip(row_loss, row_mask):
            val = _to_finite_float(token_val, "token_loss")
            if not _is_strict_int(m) or m not in (0, 1):
                raise ValueError(f"mask chỉ nhận int 0 hoặc 1: {m!r}")
            if m == 1:
                kept.append(val)
        validated_rows.append(kept)

    if not validated_rows:
        return 0.0

    if loss_type == "grpo":
        comp_means = [sum(kept) / len(kept) if kept else 0.0 for kept in validated_rows]
        return float(sum(comp_means) / len(comp_means))

    total_sum = sum(sum(kept) for kept in validated_rows)
    total_count = sum(len(kept) for kept in validated_rows)
    if total_count == 0:
        return 0.0
    return float(total_sum / total_count)
