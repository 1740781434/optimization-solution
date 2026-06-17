"""
运筹优化求解器 V3（最终版本）
===========================
V3 升级内容：
  - generate_code()：将解析出的问题生成为独立可运行的 Python 求解脚本
  - 命令行交互模式：(d) 直接求解 / (g) 仅生成代码
  - 完整的中文注释和 PEP8 风格的生成代码
"""

import re
import sys
import numpy as np
from scipy.optimize import linprog
import pulp


# ===========================================================================
# 1. 问题解析（沿用 V2 核心逻辑，增加原始约束记录）
# ===========================================================================

def parse_problem(text):
    """解析决策变量、目标函数、约束条件和整数标记。

    返回:
        c              — scipy 用的目标系数向量（最大化时已取负）
        A_ub, b_ub     — <= 约束矩阵和右端项
        A_eq, b_eq     — = 约束矩阵和右端项
        bounds         — 变量边界
        var_names      — 变量名列表
        direction      — 'max' 或 'min'
        is_integer     — 各变量是否整数的布尔列表
        obj_coeffs     — 原始目标系数字典 {变量: 系数}
        raw_constraints — 原始约束列表，每项 (表达式字符串, 运算符, 右端值)
    """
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

    # 保存原始约束信息供 generate_code 使用
    raw_constraints = []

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

        # 记录原始约束
        raw_constraints.append((expr_str.strip(), op, rhs, dict(coeffs)))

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
    is_nonnegative = ('大于等于0' in text or '大于等于 0' in text or
                       '非负' in text or '必须大于等于0' in text)
    if is_nonnegative:
        print("  非负约束: x, y >= 0 (自动设置)")

    # --- 整数变量检测 ---
    is_integer = [False] * n
    integer_keywords = ['整数', '整型', '二进制', 'integer', 'binary', '非负整数']
    has_integer_kw = any(kw in text.lower() for kw in integer_keywords)
    if has_integer_kw:
        is_integer = [True] * n
        print(f"\n检测到整数关键词，变量类型: {dict(zip(var_names, ['整数'] * n))}")

    return (c, A_ub, b_ub_list, A_eq, b_eq_list, bounds,
            var_names, direction, is_integer, obj_coeffs,
            raw_constraints, is_nonnegative)


# ===========================================================================
# 2. 问题类型分类
# ===========================================================================

def classify_problem(is_integer):
    """根据整数标记识别问题类型：LP 或 MILP。"""
    if any(is_integer):
        return "MILP"
    return "LP"


# ===========================================================================
# 3. 代码自生成
# ===========================================================================

def generate_code(problem_dict):
    """将问题字典转换为一段完整、可独立运行的 Python 求解脚本。

    Args:
        problem_dict: 包含 var_names, obj_coeffs, direction, problem_type,
                      is_integer, raw_constraints, is_nonnegative 的字典。

    Returns:
        str: 完整的 Python 脚本代码。
    """
    var_names = problem_dict['var_names']
    obj_coeffs = problem_dict['obj_coeffs']
    direction = problem_dict['direction']
    problem_type = problem_dict['problem_type']
    is_integer = problem_dict['is_integer']
    raw_constraints = problem_dict['raw_constraints']
    is_nonnegative = problem_dict['is_nonnegative']

    lines = []
    # 文件头
    lines.append('"""')
    if direction == 'max':
        lines.append('最大化问题求解脚本（自动生成）')
    else:
        lines.append('最小化问题求解脚本（自动生成）')
    lines.append('=' * 50)
    lines.append(f'问题类型: {problem_type}')
    lines.append(f'求解器: {"pulp (CBC)" if problem_type == "MILP" else "scipy.optimize.linprog (HiGHS)"}')
    lines.append(f'决策变量: {", ".join(var_names)}')
    obj_str = ' + '.join(f'{obj_coeffs.get(v, 0):g}{v}' for v in var_names)
    lines.append(f'目标函数: {direction} {obj_str}')
    lines.append('"""')
    lines.append('')

    # import 语句
    if problem_type == "LP":
        lines.append('import numpy as np')
        lines.append('from scipy.optimize import linprog')
    else:
        lines.append('import pulp')
    lines.append('')
    lines.append('')

    # 参数定义区
    lines.append('# ============================================================')
    lines.append('# 参数定义')
    lines.append('# ============================================================')
    lines.append('')
    lines.append(f'# 决策变量')
    lines.append(f'var_names = {var_names}')
    lines.append('')
    lines.append(f'# 优化方向: {"最大化" if direction == "max" else "最小化"}')
    lines.append(f"direction = '{direction}'")
    lines.append('')
    lines.append('# 目标函数系数')
    for v in var_names:
        lines.append(f'c_{v} = {obj_coeffs.get(v, 0):g}')
    lines.append('')

    # 约束
    lines.append('# 约束条件')
    for i, (expr_str, op, rhs, coeffs) in enumerate(raw_constraints):
        op_str = {'<=': '<=', '>=': '>=', '=': '=='}[op]
        terms = []
        for v in var_names:
            c_val = coeffs.get(v, 0)
            if c_val != 0:
                terms.append(f'{c_val:g} * {v}')
        if not terms:
            terms = ['0']
        lines.append(f"# 约束 {i + 1}: {' + '.join(terms)} {op_str} {rhs:g}")
    if is_nonnegative:
        lines.append(f"# 非负约束: {', '.join(var_names)} >= 0")
    lines.append('')

    # 模型构建区
    lines.append('# ============================================================')
    lines.append('# 模型构建与求解')
    lines.append('# ============================================================')
    lines.append('')

    if problem_type == "LP":
        # --- LP: scipy ---
        lines.append('# 目标系数向量（scipy 默认最小化，最大化需取负）')
        coeff_parts = [f'{obj_coeffs.get(v, 0):g}' for v in var_names]
        c_vec = ', '.join(coeff_parts)
        if direction == 'max':
            lines.append(f'c = [ -({c_vec}) ]  # 取负转为最小化')
        else:
            lines.append(f'c = [{c_vec}]')
        lines.append('')

        lines.append('# 约束矩阵: A_ub @ x <= b_ub')
        ub_rows = []
        ub_rhs = []
        for _expr_str, op, rhs, coeffs in raw_constraints:
            if op == '<=':
                row = [f'{coeffs.get(v, 0):g}' for v in var_names]
                ub_rows.append('[' + ', '.join(row) + ']')
                ub_rhs.append(f'{rhs:g}')
            elif op == '>=':
                row = [f'{-coeffs.get(v, 0):g}' for v in var_names]
                ub_rows.append('[' + ', '.join(row) + ']')
                ub_rhs.append(f'{-rhs:g}')
        if ub_rows:
            lines.append('A_ub = np.array([')
            for r in ub_rows:
                lines.append(f'    {r},')
            lines.append('])')
            lines.append(f'b_ub = np.array([{", ".join(ub_rhs)}])')
        else:
            lines.append('A_ub = None')
            lines.append('b_ub = None')
        lines.append('')

        lines.append('# 变量边界: (0, None) 表示 >= 0')
        bounds_str = ', '.join(['(0, None)' for _ in var_names])
        lines.append(f'bounds = [{bounds_str}]')
        lines.append('')

        lines.append('# 调用 linprog 求解')
        lines.append('result = linprog(')
        lines.append('    c,')
        lines.append('    A_ub=A_ub,')
        lines.append('    b_ub=b_ub,')
        lines.append('    bounds=bounds,')
        lines.append("    method='highs'")
        lines.append(')')
        lines.append('')

        lines.append('# 输出结果')
        lines.append('if result.success:')
        for i, v in enumerate(var_names):
            lines.append(f'    {v} = result.x[{i}]')
        lines.append(f'    opt_val = -result.fun if direction == "max" else result.fun')
        lines.append('    print("=" * 50)')
        lines.append('    print("最优解:")')
        for v in var_names:
            lines.append(f'    print(f"  {v} = {{{v}:.4f}}")')
        lines.append('    print(f"  最优值 = {opt_val:.4f}")')
        lines.append('else:')
        lines.append("    print(f'求解失败: {result.message}')")
    else:
        # --- MILP: pulp ---
        lines.append('# 创建问题实例')
        sense_expr = 'pulp.LpMaximize' if direction == 'max' else 'pulp.LpMinimize'
        lines.append(f'prob = pulp.LpProblem("Optimization_Problem", {sense_expr})')
        lines.append('')

        lines.append('# 定义决策变量')
        for i, v in enumerate(var_names):
            cat = "'Integer'" if is_integer[i] else "'Continuous'"
            lines.append(f'{v} = pulp.LpVariable("{v}", lowBound=0, cat={cat})')
        lines.append('')

        lines.append('# 设置目标函数')
        obj_terms = ' + '.join(f'{obj_coeffs.get(v, 0):g} * {v}' for v in var_names)
        lines.append(f'prob += {obj_terms}, "Objective"')
        lines.append('')

        lines.append('# 添加约束')
        for i, (_expr_str, op, rhs, coeffs) in enumerate(raw_constraints):
            terms = ' + '.join(f'{coeffs.get(v, 0):g} * {v}' for v in var_names if coeffs.get(v, 0) != 0)
            if not terms:
                terms = '0'
            if op == '<=':
                lines.append(f'prob += {terms} <= {rhs:g}, "Constraint_{i + 1}"')
            elif op == '>=':
                lines.append(f'prob += {terms} >= {rhs:g}, "Constraint_{i + 1}"')
            elif op == '=':
                lines.append(f'prob += {terms} == {rhs:g}, "Constraint_{i + 1}"')
        lines.append('')

        lines.append('# 求解')
        lines.append('prob.solve(pulp.PULP_CBC_CMD(msg=False))')
        lines.append('')

        lines.append('# 输出结果')
        lines.append('if pulp.LpStatus[prob.status] == "Optimal":')
        lines.append('    print("=" * 50)')
        lines.append('    print("最优解:")')
        for v in var_names:
            lines.append(f'    print(f"  {v} = {{pulp.value({v}):.4f}}")')
        lines.append('    print(f"  最优值 = {pulp.value(prob.objective):.4f}")')
        lines.append('else:')
        lines.append('    print(f"求解失败，状态: {pulp.LpStatus[prob.status]}")')

    lines.append('')
    return '\n'.join(lines)


# ===========================================================================
# 4. LP 求解器（scipy）
# ===========================================================================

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


# ===========================================================================
# 5. MILP 求解器（pulp + CBC）
# ===========================================================================

def solve_milp(var_names, obj_coeffs, direction, A_ub, b_ub_list, A_eq,
               b_eq_list, is_integer):
    """使用 pulp (CBC) 求解混合整数线性规划。"""
    sense = pulp.LpMaximize if direction == 'max' else pulp.LpMinimize
    prob = pulp.LpProblem("MILP_Problem", sense)

    cat_map = {True: 'Integer', False: 'Continuous'}
    vars_pulp = {}
    for i, name in enumerate(var_names):
        cat = cat_map[is_integer[i]]
        vars_pulp[name] = pulp.LpVariable(name, lowBound=0, cat=cat)

    # 目标函数
    prob += pulp.lpSum([obj_coeffs.get(v, 0.0) * vars_pulp[v]
                        for v in var_names]), "Objective"

    # <= 约束
    if A_ub:
        for i, row in enumerate(A_ub):
            prob += (pulp.lpSum([row[j] * vars_pulp[var_names[j]]
                                  for j in range(len(var_names))])
                     <= b_ub_list[i]), f"Constraint_ub_{i}"

    # = 约束
    if A_eq:
        for i, row in enumerate(A_eq):
            prob += (pulp.lpSum([row[j] * vars_pulp[var_names[j]]
                                  for j in range(len(var_names))])
                     == b_eq_list[i]), f"Constraint_eq_{i}"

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


# ===========================================================================
# 6. 主函数（命令行交互模式）
# ===========================================================================

def main():
    # =======================================================================
    # 测试用例（硬编码）
    # =======================================================================
    text = (
        "最大化利润 7x + 6y，"
        "约束 x + 2y <= 20，"
        "3x + y <= 25，"
        "x和y非负整数。"
    )

    print("=" * 60)
    print("运筹优化求解器 V3（最终版本）")
    print("=" * 60)
    print(f"\n输入文本:\n{text}\n")

    # -------- 解析 --------
    print("-" * 60)
    print("解析结果:")
    print("-" * 60)

    (c, A_ub, b_ub, A_eq, b_eq, bounds,
     var_names, direction, is_integer, obj_coeffs,
     raw_constraints, is_nonnegative) = parse_problem(text)

    # -------- 分类 --------
    problem_type = classify_problem(is_integer)
    solver_name = ("scipy.optimize.linprog (HiGHS)" if problem_type == "LP"
                   else "pulp (CBC)")

    print("\n" + "-" * 60)
    print(f"【自动识别的问题类型】{problem_type}")
    print(f"【选用的求解器】{solver_name}")
    print("-" * 60)

    # -------- 命令行交互 --------
    while True:
        print("\n请选择模式：(d) 直接求解 (g) 仅生成代码")
        choice = input(">>> ").strip().lower()

        if choice == 'd':
            # ---------- 直接求解 ----------
            print("\n求解中...")

            if problem_type == "LP":
                solve_lp(c, A_ub, b_ub, A_eq, b_eq, bounds,
                         var_names, direction)
            else:
                solve_milp(var_names, obj_coeffs, direction,
                           A_ub, b_ub, A_eq, b_eq, is_integer)
            break

        elif choice == 'g':
            # ---------- 仅生成代码 ----------
            problem_dict = {
                'var_names': var_names,
                'obj_coeffs': obj_coeffs,
                'direction': direction,
                'problem_type': problem_type,
                'is_integer': is_integer,
                'raw_constraints': raw_constraints,
                'is_nonnegative': is_nonnegative,
            }
            generated = generate_code(problem_dict)
            print("\n" + "=" * 60)
            print("生成的独立求解脚本:")
            print("=" * 60)
            print(generated)
            print("=" * 60)
            print("[提示] 以上代码可直接复制保存为 .py 文件独立运行。")
            break

        else:
            print("无效选择，请重新输入。")


if __name__ == '__main__':
    main()
