# DIFFERENTIAL EQUATIONS SOLVER
# ==========================================
import sympy as sp
import numpy as np
import matplotlib.pyplot as plt
import re

D = sp.Symbol('D')
lam = sp.Symbol('lambda')
x = sp.Symbol('x')
yH_sym = sp.Symbol('yH')
y_sym = sp.Symbol('y')
y_x = sp.Function('y')(x)

SUPERSCRIPTS = {
    '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴',
    '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹'
}
def to_superscript(n):
    return "".join(SUPERSCRIPTS[ch] for ch in str(n))

def format_d_operator(poly_expr):
    poly = sp.Poly(sp.expand(poly_expr), D)
    terms_dict = poly.as_dict()
    parts = []

    for exp_tuple in sorted(terms_dict.keys(), reverse=True):
        deg = exp_tuple[0]
        coeff = sp.simplify(terms_dict[exp_tuple])

        if coeff == 0:
            continue
        # Build D part
        if deg == 0:
            d_part = ""
        elif deg == 1:
            d_part = "D"
        else:
            d_part = f"D{to_superscript(deg)}"
        # Build coefficient part
        coeff_str = sp.sstr(coeff)
        if deg == 0:
            term_str = coeff_str
        else:
            if coeff == 1:
                term_str = d_part
            elif coeff == -1:
                term_str = f"-{d_part}"
            else:
                term_str = f"{coeff_str}{d_part}"
        if not parts:
            parts.append(term_str)
        else:
            if term_str.startswith("-"):
                parts.append(f"- {term_str[1:]}")
            else:
                parts.append(f"+ {term_str}")
    return " ".join(parts) if parts else "0"
def standard_ode_to_d_operator(eq_text):
    text = eq_text.strip().replace("^", "**")
    if "y" not in text and re.search(r"\bD\b", text):
        if "=" in text:
            left, right = text.split("=", 1)
            return sp.expand(
                sp.sympify(left, locals={'D': D})
                - sp.sympify(right, locals={'D': D})
            )
        return sp.expand(sp.sympify(text, locals={'D': D}))

    if "=" in text:
        left, right = text.split("=", 1)
    else:
        left, right = text, "0"
    def parse_side(side_str):
        s = side_str.strip()
        if not s:
            return sp.Integer(0)
        s = re.sub(
            r"y\*\*\(\s*(\d+)\s*\)",
            lambda m: f"(D**{m.group(1)} * y)",
            s
        )
        s = re.sub(
            r"y('+)",
            lambda m: f"(D**{len(m.group(1))} * y)",
            s
        )
        s = re.sub(r"(\d)\s*\(", r"\1*(", s)
        s = re.sub(r"(\d)\s*y\b", r"\1*y", s)
        s = re.sub(r"\)\s*y\b", r")*y", s)
        expr = sp.sympify(s, locals={'y': y_x, 'D': D, 'x': x})
        expr = sp.expand(expr)
        coeff = expr.coeff(y_x)
        remainder = sp.expand(expr - coeff * y_x)
        if remainder != 0:
            raise ValueError(
                "Only linear homogeneous equations in y with constant coefficients are supported."
            )
        if coeff.has(x):
            raise ValueError(
                "Equation must have constant coefficients (no x inside coefficients)."
            )
        return sp.expand(coeff)
    return sp.expand(parse_side(left) - parse_side(right))
def solve_differential_equation():
    print("\n====================================")
    print(" DIFFERENTIAL EQUATIONS SOLVER")
    print("====================================")
    print("\nEnter a differential equation: ")
    print("(Example OIS equation: y'' + 240y' + 40000y = 0)")
    equation = input("\nEnter an equation: ")
    try:
        operator = standard_ode_to_d_operator(equation)
        polynomial = sp.Poly(operator, D)
        if polynomial.degree() < 1:
            raise ValueError("Invalid differential equation.")
        
        # STEP 1: OPERATOR D FORM (EXPONENT NUMBERS, NO ** OR *)
        print("\n1. Operator D Form:")
        print(f"({format_d_operator(operator)}) y = 0")

        # STEP 2: AUXILIARY EQUATION USING LAMBDA
        print("\n2. Auxiliary Equation:")
        aux_expr = operator.subs(D, lam)
        sp.pprint(sp.Eq(aux_expr, 0))

        # STEP 3: FIND ROOTS OF λ
        roots = sp.roots(polynomial.as_expr(), D)
        if sum(roots.values()) != polynomial.degree():
            print("Could not find all roots.")
            return
        print("\n3. Roots of λ:")
        for root in roots:
            print(f"λ = {sp.simplify(root)}")

        # STEP 4: IDENTIFY CASE
        real_roots = []
        complex_roots = []
        for root in roots:
            im_part = sp.simplify(sp.im(root))
            re_part = sp.simplify(sp.re(root))
            if im_part == 0 and re_part.is_real is not False:
                real_roots.append(root)
            elif im_part != 0:
                complex_roots.append(root)
            else:
                raise ValueError(f"Could not classify root: {root}")
        repeated = any(m > 1 for m in roots.values())
        distinct_real = len(real_roots) > 1 and not repeated
        print("\n4. Case:")
        cases = []
        if distinct_real or (len(real_roots) == 1 and not repeated):
            cases.append("real and different")
        if repeated:
            cases.append("real and repeated")
        if complex_roots:
            cases.append("complex")
        print(", ".join(cases))

        # STEP 5: GENERAL SOLUTION Yh
        print("\n5. General Solution (yH):")
        terms = []
        constants = []
        count = 1
        used_roots = set()
        for root, multiplicity in roots.items():
            if root in used_roots:
                continue
            if root in real_roots:
                for j in range(multiplicity):
                    C = sp.Symbol(f'C{count}')
                    constants.append(C)
                    terms.append(C * x**j * sp.exp(root * x))
                    count += 1
                used_roots.add(root)
            else:
                a = sp.simplify(sp.re(root))
                b = sp.simplify(sp.im(root))

                if b.is_negative is True or sp.im(root).is_negative is True:
                    continue
                b_pos = sp.Abs(b)
                conjugate_root = sp.conjugate(root)
                if roots.get(conjugate_root) != multiplicity:
                    raise ValueError("Complex roots must be conjugate pairs.")
                for j in range(multiplicity):
                    C1 = sp.Symbol(f'C{count}')
                    C2 = sp.Symbol(f'C{count + 1}')
                    constants.extend([C1, C2])
                    terms.append(
                        x**j * sp.exp(a * x) * (
                            C1 * sp.cos(b_pos * x)
                            + C2 * sp.sin(b_pos * x)
                        )
                    )
                    count += 2
                used_roots.add(root)
                used_roots.add(conjugate_root)
        yh = sp.simplify(sum(terms))
        sp.pprint(sp.Eq(yH_sym, yh))
        
        # STEP 6: INITIAL / BOUNDARY CONDITIONS
        print("\n6. Conditions:")
        print("Examples: y(0)=0.5")
        print("          y'(0)=0")
        print("Type done when finished.")
        conditions = []
        pattern = r"y('*)\s*\(\s*([^)]*)\s*\)\s*=\s*(.+)"
        while True:
            condition = input("\nEnter a condition: ").strip()
            if condition.lower() == "done":
                break
            match = re.fullmatch(pattern, condition)
            if not match:
                print("Invalid format. Example: y'(0)=2")
                continue
            try:
                order = len(match.group(1))
                point = sp.sympify(match.group(2), locals={'pi': sp.pi, 'e': sp.E})
                value = sp.sympify(match.group(3), locals={'pi': sp.pi, 'e': sp.E})
                expression = sp.diff(yh, x, order).subs(x, point)
                conditions.append(sp.simplify(expression - value))
            except Exception:
                print("Invalid condition. Try again.")
        # ======================================
        # GRAPHICAL REPRESENTATION
        print("\n---GRAPHICAL REPRESENTATION ---")
        if conditions:
            solutions = sp.solve(conditions, constants, dict=True)
            if solutions:
                particular = sp.simplify(yh.subs(solutions[0]))
                remaining_constants = particular.free_symbols.intersection(
                    set(constants)
                )
                print("\nSolved Solution:")
                sp.pprint(sp.Eq(y_sym, particular))
                if remaining_constants:
                    print("\nNot enough conditions to determine a unique solution.")
                else:
                    particular_function = sp.lambdify(x, particular, modules="numpy")
                    x_values = np.linspace(0, 0.2, 2000)
                    y_values = np.asarray(particular_function(x_values))
                    y_values = np.broadcast_to(y_values, x_values.shape)
                    if np.iscomplexobj(y_values):
                        if np.allclose(y_values.imag, 0, atol=1e-10):
                            y_values = y_values.real
                        else:
                            raise ValueError(
                                "The solution is complex-valued and cannot be plotted as a real curve."
                            )
                    plt.figure(figsize=(10, 6))
                    plt.plot(
                        x_values,
                        y_values,
                        color='blue',
                        linewidth=2,
                        label='Graphical Representation'
                    )
                    plt.title('Graphical Representation', fontsize=14)
                    plt.xlabel('x', fontsize=12)
                    plt.ylabel('y(x)', fontsize=12)
                    plt.axhline(0, color='black', linewidth=0.7)
                    plt.axvline(0, color='black', linewidth=0.7)
                    plt.grid(True)
                    plt.legend()
                    plt.tight_layout()
                    plt.show()
                    print("\nGraphical Representation displayed successfully!")
            else:
                print("No solution satisfies the conditions.")
        else:
            print("No conditions entered.")
            
        print("\n====================================")
        print("       PROGRAM COMPLETED")
        print("====================================")
    except Exception as error:
        print("\nERROR:", error)
        print("Please check your input and try again.")
# RUN THE PROGRAM
solve_differential_equation()
