"""Simple analytical probability example for bias-simul."""

from bias_simul import (
    dwcr95,
    p_nir_says_acceptable_given_material_truly_unacceptable,
    p_nir_says_unacceptable_given_material_truly_acceptable,
)


def main() -> None:
    target = 100.0
    lower_limit = 80.0
    upper_limit = 120.0
    bias = 0.0
    rmsep = 10.0
    low_side_true = 75.0
    high_side_true = 125.0

    print("Simple NIR diversion-decision probability example")
    print(f"DWCR95: {dwcr95(rmsep, lower_limit, upper_limit):.4f}")
    print(
        "P(NIR says unacceptable | material is truly acceptable at 100): "
        f"{p_nir_says_unacceptable_given_material_truly_acceptable(target, bias, rmsep, lower_limit, upper_limit):.4f}"
    )
    print(
        "P(NIR says acceptable | material is truly unacceptable at 75): "
        f"{p_nir_says_acceptable_given_material_truly_unacceptable(low_side_true, bias, rmsep, lower_limit, upper_limit):.4f}"
    )
    print(
        "P(NIR says acceptable | material is truly unacceptable at 125): "
        f"{p_nir_says_acceptable_given_material_truly_unacceptable(high_side_true, bias, rmsep, lower_limit, upper_limit):.4f}"
    )


if __name__ == "__main__":
    main()
