"""
运筹优化求解器 V2
===============
V2 升级内容：
  - classify_problem() 自动识别 LP / MILP
  - 求解器路由：LP → scipy.linprog；MILP → pulp (CBC)
  - 输出中新增问题类型与选用求解器信息
"""

import re
import numpy as np
from scipy.optimize import linprog
import pulp


# ---------------------------------------------------------------------------
# 1. 问题解析（沿用 V1 核心逻辑，增加整数变量标记）
# ---------------------------------------------------------------------------

def parse_problem(text):
    """Parse decision variables, objective, constraints, and integer flags."""
    # --- 决策变量 ---
    all_single_letters = set(re.findall(r'(?<![a-zA-Z])[a-zA-Z](?![a-zA-Z])', text))
    var_names = sorted([v for v in all_single_letters if v.lower() in ('x', 'y', 'z')])
    if not var_names:
        var_names = ['x', 'y']

    n = len(var_names)
    print(f"决策变量: {var_names}")

    # --- 优化方向 ---
    if '最大' in text or 'max' in text.lower():
        direction = 'max'
        print("优化方向: 最大化")
    else:
        direction = 'min'
        print("优化方向: 最小化")

    # --- 目标系数 ---
    obj_part = text
    for delim in ['约束', '限制', 'subject to', 's.t.', 'st ']:
        if delim in text:
            obj_part = text.split(delim, 1)[0]
            break

    obj_coeffs = {}
    term_pattern = r'(\d*\.?\d+)\s*([a-zA-Z])'
    all_terms = re.findall(term_pattern, obj_part)
    for coeff_str, var in all_terms:
        if var in var_names and coeff_str:
            obj_coeffs[var] = float(coeff_str)

    for v in var_names:
        if v not in obj_coeffs:
            if re.search(rf'(?<![a-zA-Z0-9]){v}(?![a-zA-Z0-9])', obj_part):
                obj_coeffs[v] = 1.0

    print(f"目标系数: {obj_coeffs}")

    c_raw = [obj_coeffs.get(v, 0.0) for v in var_names]
    if direction == 'max':
        c = [-coeff for coeff in c_raw]
        print(f"linprog目标向量(取负): {c}")
    else:
        c = c_raw
        print(f"linprog目标向量: {c}")

    # --- 约束 ---
    A_ub = []
    b_ub_list = []
    A_eq = []
    b_eq_list = []
    bounds = [(0, None) for _ in range(n)]

    print("\n约束条件:")

    if '约束' in text:
        constraint_text = text.split('约束', 1)[1]
    else:
        constraint_text = text

    constraint_pattern = r'([^，。；;:：]*?)\s*(<=|>=|=)\s*(\d+\.?\d*)'
    constraints = re.findall(constraint_pattern, constraint_text)

    for expr_str, op, rhs_str in constraints:
        rhs = float(rhs_str)
        coeffs = {v: 0.0 for v in var_names}
        terms = re.findall(term_pattern, expr_str)
        for coeff_str, var in terms:
            if var in var_names:
                coeff = float(coeff_str) if coeff_str and coeff_str != '' else 1.0
                coeffs[var] = coeff

        for v in var_names:
            if coeffs[v] == 0.0 and re.search(rf'(?<!\d){v}(?!\d)', expr_str):
                coeffs[v] = 1.0

        row = [coeffs[v] for v in var_names]

        if op == '<=':
            A_ub.append(row)
            b_ub_list.append(rhs)
            print(f"  {' + '.join(f'{coeffs[v]}{v}' for v in var_names if coeffs[v] != 0)} <= {rhs}")
        elif op == '>=':
            A_ub.append([-coeff for coeff in row])
            b_ub_list.append(-rhs)
            print(f"  {' + '.join(f'{coeffs[v]}{v}' for v in var_names if coeffs[v] != 0)} >= {rhs}")
        elif op == '=':
            A_eq.append(row)
            b_eq_list.append(rhs)
            print(f"  {' + '.join(f'{coeffs[v]}{v}' for v in var_names if coeffs[v] != 0)} = {rhs}")

    # 非负约束
    if '大于等于0' in text or '大于等于 0' in text or '非负' in text or '必须大于等于0' in text:
        print("  非负约束: x, y >= 0 (自动设置)")

    # --- 整数变量检测 ---
    # 如果文本中出现"整数"、"整型"、"二进制"等关键词，标记变量为整数
    is_integer = [False] * n
    integer_keywords = ['整数', '整型', '二进制', 'integer', 'binary', '非负整数']
    has_integer_kw = any(kw in text.lower() for kw in integer_keywords)
    if has_integer_kw:
        is_integer = [True] * n
        print(f"\n检测到整数关键词，变量类型: {dict(zip(var_names, ['整数']*n))}")

    return c, A_ub, b_ub_list, A_eq, b_eq_list, bounds, var_names, direction, is_integer, obj_coeffs


# ---------------------------------------------------------------------------
# 2. 问题类型分类
# ---------------------------------------------------------------------------

def classify_problem(is_integer):
    """
    根据整数标记识别问题类型。
    - 任意变量为整数 → MILP
    - 全部为连续变量 → LP
    """
    if any(is_integer):
        return "MILP"
    return "LP"


# ---------------------------------------------------------------------------
# 3. LP 求解器（scipy）
# ---------------------------------------------------------------------------

def solve_lp(c, A_ub, b_ub, A_eq, b_eq, bounds, var_names, direction):
    """使用 scipy.optimize.linprog 求解线性规划。"""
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


# ---------------------------------------------------------------------------
# 4. MILP 求解器（pulp + CBC）
# ---------------------------------------------------------------------------

def solve_milp(var_names, obj_coeffs, direction, A_ub, b_ub_list, A_eq,
               b_eq_list, is_integer):
    """使用 pulp (CBC) 求解混合整数线性规划。"""
    # 创建问题
    sense = pulp.LpMaximize if direction == 'max' else pulp.LpMinimize
    prob = pulp.LpProblem("MILP_Problem", sense)

    # 创建决策变量
    cat_map = {True: 'Integer', False: 'Continuous'}
    vars_pulp = {}
    for i, name in enumerate(var_names):
        cat = cat_map[is_integer[i]]
        vars_pulp[name] = pulp.LpVariable(name, lowBound=0, cat=cat)

    # 设置目标函数
    prob += pulp.lpSum([obj_coeffs.get(v, 0.0) * vars_pulp[v] for v in var_names]), "Objective"

    # 添加 <= 约束
    if A_ub:
        for i, row in enumerate(A_ub):
            # 注意：A_ub 中 >= 已被转为 -row <= -rhs，所以全部是 <= 形式
            # 但我们需要区分原始运算符。在 parse_problem 中：
            #   <= → row, rhs 直接传入
            #   >= → -row, -rhs（已转为 <=）
            # 因此这里全都是 row * x <= rhs
            prob += (pulp.lpSum([row[j] * vars_pulp[var_names[j]]
                                  for j in range(len(var_names))])
                     <= b_ub_list[i]), f"Constraint_ub_{i}"

    # 添加 = 约束
    if A_eq:
        for i, row in enumerate(A_eq):
            prob += (pulp.lpSum([row[j] * vars_pulp[var_names[j]]
                                  for j in range(len(var_names))])
                     == b_eq_list[i]), f"Constraint_eq_{i}"

    # 求解
    prob.solve(pulp.PULP_CBC_CMD(msg=False))

    status_str = pulp.LpStatus[prob.status]
    print(f"\n求解状态: {status_str}")
    print(f"成功: {prob.status == pulp.LpStatusOptimal}")

    if prob.status == pulp.LpStatusOptimal:
        print("\n" + "=" * 60)
        print("最优解:")
        print("=" * 60)
        for v in var_names:
            print(f"  {v} = {pulp.value(vars_pulp[v]):.4f}")
        print(f"  最优{'利润' if direction == 'max' else '值'} = {pulp.value(prob.objective):.4f}")
    else:
        print(f"求解未达到最优。状态: {status_str}")


# ---------------------------------------------------------------------------
# 5. 主函数
# ---------------------------------------------------------------------------

def main():
    # =======================================================================
    # 测试用例（硬编码）
    # =======================================================================
    text = (
        "我要最大化利润 5x + 4y，"
        "约束是 x + y <= 10，"
        "2x + y <= 15，"
        "x和y是非负整数。"
    )

    print("=" * 60)
    print("运筹优化求解器 V2")
    print("=" * 60)
    print(f"\n输入文本:\n{text}\n")

    # -------- 解析 --------
    print("-" * 60)
    print("解析结果:")
    print("-" * 60)

    c, A_ub, b_ub, A_eq, b_eq, bounds, var_names, direction, is_integer, obj_coeffs = \
        parse_problem(text)

    # -------- 分类 --------
    problem_type = classify_problem(is_integer)
    solver_name = "scipy.optimize.linprog (HiGHS)" if problem_type == "LP" else "pulp (CBC)"

    print("\n" + "-" * 60)
    print(f"【自动识别的问题类型】{problem_type}")
    print(f"【选用的求解器】{solver_name}")
    print("-" * 60)

    # -------- 求解器路由 --------
    print("\n求解中...")

    if problem_type == "LP":
        solve_lp(c, A_ub, b_ub, A_eq, b_eq, bounds, var_names, direction)
    else:
        solve_milp(var_names, obj_coeffs, direction, A_ub, b_ub, A_eq, b_eq,
                   is_integer)


if __name__ == '__main__':
    main()
