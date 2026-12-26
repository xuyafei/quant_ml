
import pytest

from src.llm.sampling_experiment import (
    SamplingConfig,
    softmax,
    apply_top_k,
    apply_top_p,
    sample_token,
)


def test_softmax_probability_sum():

    probabilities = softmax(
        [2.0, 1.0, 0.0],
        temperature=1.0,
    )

    assert sum(probabilities) == pytest.approx(1.0)

    assert probabilities[0] > probabilities[1]
    assert probabilities[1] > probabilities[2]


def test_temperature_zero_is_greedy():

    probabilities = softmax(
        [1.0, 3.0, 2.0],
        temperature=0,
    )

    assert probabilities == [0.0, 1.0, 0.0]


def test_low_temperature_makes_distribution_sharper():

    logits = [2.0, 1.0, 0.0]

    low = softmax(
        logits,
        temperature=0.2,
    )

    high = softmax(
        logits,
        temperature=2.0,
    )

    assert low[0] > high[0]


def test_top_k_keeps_only_k_tokens():

    probabilities = [
        0.4,
        0.3,
        0.2,
        0.1,
    ]

    result = apply_top_k(
        probabilities,
        k=2,
    )

    assert result == pytest.approx(
        [4 / 7, 3 / 7, 0.0, 0.0]
    )

    assert sum(result) == pytest.approx(1.0)


def test_top_p_keeps_minimum_probability_mass():

    probabilities = [
        0.4,
        0.3,
        0.2,
        0.1,
    ]

    result = apply_top_p(
        probabilities,
        p=0.65,
    )

    # 前两个候选的累计概率为 0.7，
    # 已经达到并超过 0.65。
    assert result == pytest.approx(
        [4 / 7, 3 / 7, 0.0, 0.0]
    )


def test_top_p_one_keeps_all_tokens():

    probabilities = [
        0.4,
        0.3,
        0.2,
        0.1,
    ]

    result = apply_top_p(
        probabilities,
        p=1.0,
    )

    assert result == pytest.approx(probabilities)


def test_invalid_temperature():

    with pytest.raises(ValueError):
        softmax(
            [1.0, 2.0],
            temperature=-1,
        )


def test_invalid_top_p():

    with pytest.raises(ValueError):
        apply_top_p(
            [0.5, 0.5],
            p=0,
        )


def test_invalid_top_k():

    with pytest.raises(ValueError):
        apply_top_k(
            [0.5, 0.5],
            k=0,
        )


def test_sampling_is_reproducible_with_seed():

    tokens = [
        "增长",
        "下降",
        "保持",
    ]

    logits = [
        2.0,
        1.0,
        0.5,
    ]

    config = SamplingConfig(
        temperature=0.8,
        top_p=1.0,
    )

    first = sample_token(
        tokens,
        logits,
        config,
        seed=42,
    )

    second = sample_token(
        tokens,
        logits,
        config,
        seed=42,
    )

    assert first == second


def test_sampling_rejects_length_mismatch():

    config = SamplingConfig()

    with pytest.raises(ValueError):
        sample_token(
            ["增长", "下降"],
            [1.0],
            config,
        )
