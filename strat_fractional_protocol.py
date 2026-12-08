
"""
STRAT Quantization Utilities
============================

Reusable STRAT implementations for distributed gradient experiments.

Methods:
    1. quantize_strat
       Canonical STRAT dependent stochastic rounding.

    2. quantize_strat_fractional_protocol
       STRAT using (lower integer level, fractional probability)
       messages between workers and coordinator.

No model, dataset, optimizer, or training-loop dependencies.
"""

import torch


# ---------------------------------------------------------
# Shared symmetric quantization scale
# ---------------------------------------------------------

def shared_symmetric_scale(worker_grads, bits):
    """
    Compute one symmetric quantization scale shared by all workers
    and all parameter tensors.

    Signed integer levels:
        [-qmax, ..., qmax]

    where:
        qmax = 2^(bits-1) - 1
    """

    if bits < 2:
        raise ValueError("bits must be at least 2.")

    qmax = 2 ** (bits - 1) - 1

    max_abs = max(
        tensor.detach().abs().max().item()
        for worker in worker_grads
        for tensor in worker
    )

    scale = max(max_abs / qmax, 1e-12)

    return scale, qmax


# ---------------------------------------------------------
# Canonical STRAT
# ---------------------------------------------------------

def quantize_strat(worker_grads, scale, qmax, generator):
    """
    Canonical STRAT dependent stochastic rounding.

    Inputs:
        worker_grads:
            List of workers, each containing a list of gradient tensors.

        scale:
            Shared quantization spacing.

        qmax:
            Maximum absolute integer quantization level.

        generator:
            PyTorch random generator.

    Returns:
        Quantized gradients in the same structure as worker_grads.

    Uses:
        Random worker permutation and one shared uniform offset
        per coordinate.
    """

    workers = len(worker_grads)
    parameter_count = len(worker_grads[0])

    quantized = [[None] * parameter_count for _ in range(workers)]

    for parameter_idx in range(parameter_count):

        stacked = torch.stack(
            [worker_grads[w][parameter_idx] for w in range(workers)],
            dim=0
        )

        z = torch.clamp(stacked / scale, -qmax, qmax)

        lower = torch.floor(z)
        probability = z - lower

        # Random worker ordering
        permutation = torch.randperm(
            workers,
            generator=generator,
            device=stacked.device
        )

        probability_perm = probability.index_select(0, permutation)

        # Cumulative fractional probabilities
        cumulative = torch.cumsum(probability_perm, dim=0)

        previous = torch.cat(
            [torch.zeros_like(cumulative[:1]), cumulative[:-1]],
            dim=0
        )

        # One shared uniform offset per coordinate
        uniform = torch.rand(
            probability.shape[1:],
            generator=generator,
            device=stacked.device,
            dtype=probability.dtype
        ).unsqueeze(0)

        rounded_up_perm = (
            torch.floor(cumulative + uniform)
            - torch.floor(previous + uniform)
        )

        # Restore original worker ordering
        rounded_up = torch.empty_like(rounded_up_perm)

        rounded_up.index_copy_(
            0, permutation, rounded_up_perm
        )

        quantized_stacked = (lower + rounded_up) * scale

        for worker_id in range(workers):
            quantized[worker_id][parameter_idx] = (
                quantized_stacked[worker_id]
            )

    return quantized


# ---------------------------------------------------------
# STRAT fractional-value protocol
# ---------------------------------------------------------

def quantize_strat_fractional_protocol(
    worker_grads, scale, qmax, generator
):
    """
    STRAT using a fractional-value communication interface.

    Worker side:
        1. Compute z = g / scale.
        2. Compute lower = floor(z).
        3. Compute p = z - lower.
        4. Send (lower, p) to the coordinator.

    Coordinator side:
        1. Receive lower integer levels and fractional probabilities.
        2. Apply STRAT dependent rounding to the probabilities.
        3. Reconstruct quantized gradients.

    Returns:
        quantized:
            Quantized gradients in the original worker structure.

        scale:
            Shared quantization spacing.

        communication:
            Approximate communication payload accounting.

    Note:
        This implementation uses int32 for lower and float32 for p.
        Therefore, the fractional representation costs 8 bytes
        per coordinate, excluding metadata.
    """

    workers = len(worker_grads)
    parameter_count = len(worker_grads[0])

    # -----------------------------------------------------
    # Worker-side decomposition
    # -----------------------------------------------------

    lower_messages = []
    probability_messages = []

    for worker in range(workers):

        worker_lower = []
        worker_probability = []

        for grad in worker_grads[worker]:

            z = torch.clamp(grad / scale, -qmax, qmax)

            lower = torch.floor(z)
            probability = z - lower

            worker_lower.append(lower.to(torch.int32))
            worker_probability.append(probability.to(torch.float32))

        lower_messages.append(worker_lower)
        probability_messages.append(worker_probability)

    # -----------------------------------------------------
    # Coordinator-side STRAT
    # -----------------------------------------------------

    quantized = [[None] * parameter_count for _ in range(workers)]

    for parameter_idx in range(parameter_count):

        lower_stack = torch.stack(
            [
                lower_messages[w][parameter_idx]
                for w in range(workers)
            ],
            dim=0
        ).to(torch.float32)

        probability = torch.stack(
            [
                probability_messages[w][parameter_idx]
                for w in range(workers)
            ],
            dim=0
        )

        permutation = torch.randperm(
            workers,
            generator=generator,
            device=probability.device
        )

        probability_perm = probability.index_select(
            0, permutation
        )

        cumulative = torch.cumsum(probability_perm, dim=0)

        previous = torch.cat(
            [torch.zeros_like(cumulative[:1]), cumulative[:-1]],
            dim=0
        )

        uniform = torch.rand(
            probability.shape[1:],
            generator=generator,
            device=probability.device,
            dtype=probability.dtype
        ).unsqueeze(0)

        rounded_up_perm = (
            torch.floor(cumulative + uniform)
            - torch.floor(previous + uniform)
        )

        rounded_up = torch.empty_like(rounded_up_perm)

        rounded_up.index_copy_(
            0, permutation, rounded_up_perm
        )

        q_stack = (lower_stack + rounded_up) * scale

        for worker in range(workers):
            quantized[worker][parameter_idx] = q_stack[worker]

    # -----------------------------------------------------
    # Communication accounting
    # -----------------------------------------------------

    elements_per_worker = sum(
        tensor.numel() for tensor in worker_grads[0]
    )

    lower_bytes = workers * elements_per_worker * 4
    probability_bytes = workers * elements_per_worker * 4

    scale_summary_bytes = workers * 4

    fractional_payload_bytes = lower_bytes + probability_bytes

    fp32_gradient_bytes = (
        workers * elements_per_worker * 4
    )

    communication = {
        "lower_payload_bytes": lower_bytes,
        "fractional_payload_bytes": probability_bytes,
        "total_payload_bytes": fractional_payload_bytes,
        "scale_summary_bytes": scale_summary_bytes,
        "total_worker_to_coordinator_bytes": (
            fractional_payload_bytes + scale_summary_bytes
        ),
        "fp32_gradient_bytes_comparison": fp32_gradient_bytes,
    }

    return quantized, scale, communication
