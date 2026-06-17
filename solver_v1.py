import re
import numpy as np
from scipy.optimize import linprog


def parse_problem(text):
    """Parse decision variables, objective, and constraints from text."""
    # Detect single-letter variable names (x, y are standard)
    # Look for single letters used as variables: they appear in contexts like
    # "数量x", "变量y", "3x", "x + y", "x和y", "x、y", etc.
    # Strategy: find all isolated single letters (not inside words)
    all_single_letters = set(re.findall(r'(?<![a-zA-Z])[a-zA-Z](?![a-zA-Z])', text))
    # Filter: only keep x, y, z (standard math variable names)
    var_names = sorted([v for v in all_single_letters if v.lower() in ('x', 'y', 'z')])
    if not var_names:
        var_names = ['x', 'y']

    n = len(var_names)
    print(f"决策变量: {var_names}")

    # Determine maximize or minimize
    if '最大' in text or 'max' in text.lower():
        direction = 'max'
        print("优化方向: 最大化")
    else:
        direction = 'min'
        print("优化方向: 最小化")

    # --- Parse objective coefficients ---
    # The objective function is typically near keywords like 利润/目标/函数/最大化/最小
    obj_part = text
    for delim in ['约束', '限制', 'subject to', 's.t.', 'st ']:
        if delim in text:
            obj_part = text.split(delim, 1)[0]
            break

    # Find coefficient-variable pairs: "3x", "2y", "x", "-x", etc.
    obj_coeffs = {}
    # Pattern: optional digits (with optional decimal) followed by a single letter variable
    term_pattern = r'(\d*\.?\d+)\s*([a-zA-Z])'
    # Find ALL matches with explicit coefficients first (like "3x", "2y")
    all_terms = re.findall(term_pattern, obj_part)
    for coeff_str, var in all_terms:
        if var in var_names and coeff_str:
            obj_coeffs[var] = float(coeff_str)

    # Check for standalone variables without coefficient (implicit 1x)
    for v in var_names:
        if v not in obj_coeffs:
            if re.search(rf'(?<![a-zA-Z0-9]){v}(?![a-zA-Z0-9])', obj_part):
                obj_coeffs[v] = 1.0

    print(f"目标系数: {obj_coeffs}")

    # Build objective vector for linprog (which minimizes)
    # Coefficients as-is; negate later if maximizing
    c_raw = [obj_coeffs.get(v, 0.0) for v in var_names]
    if direction == 'max':
        c = [-coeff for coeff in c_raw]
        print(f"linprog目标向量(取负): {c}")
    else:
        c = c_raw
        print(f"linprog目标向量: {c}")

    # --- Parse constraints ---
    A_ub = []
    b_ub = []
    A_eq = []
    b_eq = []
    bounds = [(0, None) for _ in range(n)]  # default: >= 0

    print("\n约束条件:")

    # Split constraint section
    if '约束' in text:
        constraint_text = text.split('约束', 1)[1]
    else:
        constraint_text = text

    # Find inequality/equality constraints: look for patterns like "x + y <= 10"
    # Match: expression followed by operator followed by number
    # Operators: <=, >=, =
    constraint_pattern = r'([^，。；;:：]*?)\s*(<=|>=|=)\s*(\d+\.?\d*)'
    constraints = re.findall(constraint_pattern, constraint_text)

    for expr_str, op, rhs_str in constraints:
        rhs = float(rhs_str)
        # Parse all coefficient-variable terms in this expression
        coeffs = {v: 0.0 for v in var_names}
        terms = re.findall(term_pattern, expr_str)
        for coeff_str, var in terms:
            if var in var_names:
                coeff = float(coeff_str) if coeff_str and coeff_str != '' else 1.0
                coeffs[var] = coeff

        # Check for standalone variables without coefficient
        for v in var_names:
            if coeffs[v] == 0.0 and re.search(rf'(?<!\d){v}(?!\d)', expr_str):
                coeffs[v] = 1.0

        row = [coeffs[v] for v in var_names]

        if op == '<=':
            A_ub.append(row)
            b_ub.append(rhs)
            print(f"  {' + '.join(f'{coeffs[v]}{v}' for v in var_names if coeffs[v] != 0)} <= {rhs}")
        elif op == '>=':
            # Convert to <= by multiplying by -1
            A_ub.append([-coeff for coeff in row])
            b_ub.append(-rhs)
            print(f"  {' + '.join(f'{coeffs[v]}{v}' for v in var_names if coeffs[v] != 0)} >= {rhs}")
        elif op == '=':
            A_eq.append(row)
            b_eq.append(rhs)
            print(f"  {' + '.join(f'{coeffs[v]}{v}' for v in var_names if coeffs[v] != 0)} = {rhs}")

    # Check for non-negativity constraints in text
    if '大于等于0' in text or '大于等于 0' in text or '非负' in text or '必须大于等于0' in text:
        print("  非负约束: x, y >= 0 (自动设置)")

    return c, A_ub, b_ub, A_eq, b_eq, bounds, var_names, direction


def main():
    # Hardcoded example text
    text = (
        "我要最小化成本，"
        "决策变量是资源A数量x和资源B数量y。"
        "成本函数是 4x + 3y。"
        "约束是：需求量至少为10，即 2x + y >= 10；"
        "x和y必须大于等于0。"
    )

    print("=" * 60)
    print("运筹优化求解器 V1")
    print("=" * 60)
    print(f"\n输入文本:\n{text}\n")
    print("-" * 60)
    print("解析结果:")
    print("-" * 60)

    c, A_ub, b_ub, A_eq, b_eq, bounds, var_names, direction = parse_problem(text)

    print("\n" + "-" * 60)
    print("求解中...")
    print("-" * 60)

    if not A_ub and not A_eq:
        A_ub = None
        b_ub = None
    if not A_eq:
        A_eq = None
        b_eq = None

    result = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                     bounds=bounds, method='highs')

    print(f"\n求解状态: {result.message}")
    print(f"成功: {result.success}")

    if result.success:
        opt_value = result.fun
        if direction == 'max':
            opt_value = -opt_value
        optimal_vars = result.x

        print("\n" + "=" * 60)
        print("最优解:")
        print("=" * 60)
        for i, v in enumerate(var_names):
            print(f"  {v} = {optimal_vars[i]:.4f}")
        print(f"  最优{'利润' if direction == 'max' else '值'} = {opt_value:.4f}")
    else:
        print(f"求解失败: {result.message}")


if __name__ == '__main__':
    main()
