import numpy as np  
import sympy as sp 
from sympy import latex

#state vector evaluate
def evaluate_state_vector(y_input, order):
    state_vector = sp.Matrix(order, 1, lambda i, j: y_input.diff(t, i))
    return state_vector

#print 
def prd(expr):

    # For display in Jupyter
    from IPython.display import display, Math
    latex_str = latex(expr)
    display(Math(latex_str))
#tuple x, equations :
def Create_X(order, y_func, indep_var):
    X = sp.Matrix(order, 1, [sp.Function(f'x{i}')(indep_var) for i in range(1, order+1)])
    equations = []
    equations.append(sp.Eq(X[0, 0], y_func))
    for i in range(order -1):
        eq = sp.Eq(X[i+ 1, 0], X[i,0].diff(indep_var, 1))
        equations.append(eq)
    return X, equations

#rearrange
def Rearrange(diffeq, indep_val):
    expr = diffeq.lhs - diffeq.rhs
    expr = sp.expand(expr)
    lhs_terms = 0 #with derivitives
    rhs_terms = 0 #without derivitives
    #all additive terms
    terms = sp.Add.make_args(expr)
    for term in terms:
        #check derivitives
        if term.has(sp.Derivative): 
            lhs_terms += term
        else:
            rhs_terms -= term
    return sp.Eq(lhs_terms, rhs_terms)

#Factor_D

def Factor_D(expr, indep_var):
    terms = sp.Add.make_args(expr)
    new_terms = []
    
    for term in terms:
        # Find derivatives in this term
        derivs = list(term.atoms(sp.Derivative))
        
        if derivs:
            # Process each derivative in the term
            new_term = term
            for deriv in derivs:
                func = deriv.expr
                deriv_order = 0
                
                if len(deriv.args) > 1:
                    if isinstance(deriv.args[1], (tuple, sp.Tuple)) and len(deriv.args[1]) == 2:
                        deriv_order = deriv.args[1][1]  # Get n from (t, n)
                    else:
                        deriv_order = len([arg for arg in deriv.args[1:] if arg == indep_var])
                else:
                    deriv_order = 1
                
                new_order = deriv_order - 1
                
                if new_order > 0:
                    new_deriv = func.diff(indep_var, new_order)
                else:
                    new_deriv = func
                
                # Substitute in this term only
                new_term = new_term.subs(deriv, new_deriv)
            
            new_terms.append(new_term)
        else:
            # No derivatives, keep the term as is
            new_terms.append(term)
    
    # Build the new expression from all terms
    result = sp.Add(*new_terms)
    return result



#print equation:
def print_equation(label, expr):
    from IPython.display import display, Math
    latex_str = f"{label} = " + latex(expr)
    display(Math(latex_str))

#extract coefficients:
def extract_matrices(xdot_expressions, order):
    """
    Extract coefficient matrices A and B from state equations for any order
    """
    # Create symbols for state variables and input
    state_symbols = sp.symbols(f'x1:{order+1}')  # x1, x2, ..., xn
    u_sym = sp.symbols('u')
    
    # Initialize matrices
    A = np.zeros((order, order))
    B = np.zeros((order, 1))
    
    for i, eq in enumerate(xdot_expressions):
        # Extract coefficients for each state variable
        for j in range(order):
            A[i, j] = float(eq.coeff(state_symbols[j], 1) or 0)
        
        # Extract coefficient for input u
        # Need to handle u(t) - substitute it temporarily
        eq_temp = eq.subs(u, u_sym)
        B[i, 0] = float(eq_temp.coeff(u_sym, 1) or 0)
    
    return A, B

#generate state equations:
def generate_state_equations(yrav, order, t):
    """
    Generate state equations for nth order differential equation
    """
    # Create symbols dynamically for any order
    state_symbols = sp.symbols(f'x1:{order+1}')  # Creates x1, x2, ..., xn
    
    # Initialize storage for x and xdot expressions
    x_expressions = [None] * order
    xdot_expressions = [None] * order
    
    # Start with the rearranged equation
    current_step = Rearrange(yrav, t)
    
    # Work backwards from highest order to lowest
    for i in range(order-1, -1, -1):  # order-1, order-2, ..., 1, 0
        if i == order-1:
            # Highest order: x_n = Factor_D(lhs), x_n_dot = rhs
            x_expressions[i] = Factor_D(current_step.lhs, t)
            xdot_expressions[i] = current_step.rhs
        else:
            # Lower orders: create equation xi = 0, rearrange, factor
            temp_eq = sp.Eq(x_expressions[i+1], 0)
            next_step = Rearrange(temp_eq, t)
            x_expressions[i] = Factor_D(next_step.lhs, t)
            xdot_expressions[i] = next_step.rhs + state_symbols[i+1]
    
    # Substitute y with x1 in all expressions
    y = sp.Function('y')(t)
    x1_sym = state_symbols[0]
    
    for i in range(order):
        x_expressions[i] = x_expressions[i].subs(y, x1_sym)
        xdot_expressions[i] = xdot_expressions[i].subs(y, x1_sym)
    
    return x_expressions, xdot_expressions, state_symbols

#displate state equations:
def display_state_equations(x_expressions, xdot_expressions, order):
    """
    Display the generated state equations
    """
    for i in range(order):
        print_equation(f"x{i+1}dot", xdot_expressions[i])
        print("=======\n")

# Calculate initial conditions for any order
def calculate_initial_conditions(x_expressions, Y0, U0, t_var, y_func, u_func):
    """
    Calculate initial conditions for any order system
    """
    n = len(x_expressions)
    X0 = np.zeros((n, 1))
    subs_dict = {}
    
    # Add y derivatives up to available order
    for i in range(len(Y0)):
        if i == 0:
            subs_dict[y_func] = Y0[i]  # y(0)
        else:
            subs_dict[y_func.diff(t_var, i)] = Y0[i]  # y^(i)(0)
    
    # Add u derivatives up to available order
    for i in range(len(U0)):
        if i == 0:
            subs_dict[u_func] = U0[i]  # u(0)
        else:
            subs_dict[u_func.diff(t_var, i)] = U0[i]  # u^(i)(0)
    
    # Set t = 0
    subs_dict[t_var] = 0
    
    for i, x_expr in enumerate(x_expressions):
        try:
            # Substitute all known values
            x_value = x_expr.subs(subs_dict)
            
            # Try to simplify and evaluate
            x_value = sp.simplify(x_value)
            
            # If still symbolic, try to evaluate numerically
            if x_value.has(sp.Symbol) or x_value.has(sp.Function):
                print(f"Warning: x{i+1} expression still contains symbols: {x_value}")
                # For state-space, first state is usually y(0)
                if i == 0:
                    X0[i, 0] = Y0[0]  # x1 = y
                elif i < len(Y0):
                    X0[i, 0] = Y0[i]  # xi+1 = y^(i)
                else:
                    X0[i, 0] = 0  # Default to 0 if can't evaluate
            else:
                X0[i, 0] = float(x_value)
                
        except Exception as e:
            print(f"Warning: Could not evaluate x{i+1} initial condition: {e}")
            # Use direct state mapping as fallback
            if i == 0:
                X0[i, 0] = Y0[0]  # x1 = y(0)
            elif i < len(Y0):
                X0[i, 0] = Y0[i]  # xi+1 = y^(i)(0)
            else:
                X0[i, 0] = 0
    
    return X0

# Input validation functions
def validate_initial_conditions(order, Y0):
    """
    Validate that we have the correct number of initial conditions
    For nth order differential equation, we need n initial conditions
    """
    if len(Y0) != order:
        raise ValueError(f"For order {order} differential equation, need exactly {order} initial conditions. Got {len(Y0)}")
    return True

def parse_differential_equation(eq_string):
    """
    Parse user input string into SymPy differential equation
    Example: "y''' + 4*y'' - 3*y' + 5*y = 2*u'' - 4*u' + u"
    Handles implicit multiplication like 2y -> 2*y, 6y''' -> 6*y'''
    """
    import re
    
    t = sp.symbols('t')
    y = sp.Function('y')(t)
    u = sp.Function('u')(t)
    
    # Step 1: Handle implicit multiplication FIRST, before replacing derivatives
    # Pattern: digit(s) followed immediately by y or u (with possible derivatives)
    # Examples: 2y -> 2*y, 6y''' -> 6*y''', 3u' -> 3*u'
    eq_string = re.sub(r'(\d+)([yu])', r'\1*\2', eq_string)
    
    # Step 2: Replace derivative notations
    # Handle higher order derivatives first to avoid conflicts
    # Count consecutive apostrophes and replace accordingly
    def replace_derivatives(match):
        var = match.group(1)  # 'y' or 'u'  
        apostrophes = match.group(2)  # the apostrophes
        order = len(apostrophes)
        return f"{var}.diff(t,{order})"
    
    # Replace all derivative patterns: y', y'', y''', etc.
    eq_string = re.sub(r'([yu])(\'+)', replace_derivatives, eq_string)
    
    # Split by '=' to get LHS and RHS
    if '=' not in eq_string:
        raise ValueError("Equation must contain '=' sign")
    
    left, right = eq_string.split('=', 1)
    
    # Parse both sides
    lhs = sp.sympify(left.strip(), locals={'y': y, 'u': u, 't': t})
    rhs = sp.sympify(right.strip(), locals={'y': y, 'u': u, 't': t})
    
    return sp.Eq(lhs, rhs)

def display_matrix_summary(order, A, B, C, X0):
    """
    Display a comprehensive summary of the state-space system
    """
    print(f"\n=== ППП METHOD SYSTEM SUMMARY ===")
    print(f"System Order: {order}")
    print(f"State Variables: x1, x2, ..., x{order}")
    print(f"State-Space Form: dx/dt = Ax + Bu")
    print(f"Output Equation: y = Cx")
    print()
    
    print(f"Matrix A ({order}x{order}):")
    for i in range(order):
        row_str = "["
        for j in range(order):
            row_str += f"{int(A[i,j]):4d}"
            if j < order-1:
                row_str += " "
        row_str += "]"
        print(f"  {row_str}")
    print()
    
    print(f"Matrix B ({order}x1):")
    for i in range(order):
        print(f"  [{int(B[i,0]):4d}]")
    print()
    
    print(f"Matrix C (1x{order}):")
    row_str = "["
    for j in range(order):
        row_str += f"{int(C[0,j]):4d}"
        if j < order-1:
            row_str += " "
    row_str += "]"
    print(f"  {row_str}")
    print()
    
    print(f"Initial Conditions X0:")
    for i in range(order):
        print(f"  x{i+1}(0) = {int(X0[i,0]):4d}")
    print()

def ppp_method_application():
    """
    Main application for ППП Method analysis
    """
    print("=== ППП METHOD DIFFERENTIAL EQUATION ANALYZER ===\n")
    
    try:
        # Get differential equation from user
        print("Enter your differential equation using y', y'', y''' notation.")
        print("Example: y''' + 4*y'' - 3*y' + 5*y = 2*u'' - 4*u' + u")
        eq_input = input("Differential equation: ")
        
        # Parse the equation
        diff_eq = parse_differential_equation(eq_input)
        print(f"\nParsed equation: {diff_eq}")
        
        # Get orders
        t = sp.symbols('t')
        y = sp.Function('y')(t)
        u = sp.Function('u')(t)
        y_order = sp.ode_order(diff_eq, y)
        
        # Find highest derivative order of u
        u_derivs = []
        has_u_without_deriv = False
        
        # Look for derivative atoms specifically
        for atom in diff_eq.atoms(sp.Derivative):
            if atom.expr == u:
                if len(atom.args) > 1:
                    if isinstance(atom.args[1], (tuple, sp.Tuple)) and len(atom.args[1]) == 2:
                        u_derivs.append(atom.args[1][1])
                    else:
                        u_derivs.append(len([arg for arg in atom.args[1:] if arg == t]))
                else:
                    u_derivs.append(1)
        
        # Check if u appears without derivatives - need to check for function atoms
        for atom in diff_eq.atoms(sp.Function):
            if atom == u:
                has_u_without_deriv = True
                break
        
        if has_u_without_deriv:
            u_derivs.append(0)
            
        u_order = max(u_derivs) if u_derivs else -1
        
        print(f"Detected y order: {y_order}")
        if u_order >= 0:
            print(f"Detected u order: {u_order}")
        else:
            print("No u terms found in equation")
        
        # Get initial conditions for y
        print(f"\nFor y order {y_order}, provide {y_order} initial conditions:")
        Y0 = []
        for i in range(y_order):
            if i == 0:
                val = float(input(f"y(0) = "))
            else:
                val = float(input(f"y^({i})(0) = "))
            Y0.append(val)
        
        # Get initial conditions for u
        U0 = []
        if u_order >= 0:
            # For u with highest derivative order u_order, we need u_order initial conditions
            # u(0), u'(0), ..., u^(u_order-1)(0)
            # Special case: if u_order is 0 (just u without derivatives), we still need u(0)
            num_u_conditions = max(1, u_order) if u_order >= 0 else 0
            print(f"\nFor u order {u_order}, provide {num_u_conditions} initial conditions:")
            for i in range(num_u_conditions):
                if i == 0:
                    val = float(input(f"u(0) = "))
                else:
                    val = float(input(f"u^({i})(0) = "))
                U0.append(val)
        else:
            print("\nNo u terms in equation, skipping u initial conditions")
            U0 = [0]  # Default value for processing
        
        # Validate
        validate_initial_conditions(y_order, Y0)
        
        print("\n=== PROCESSING ===")
        
        # Generate state equations
        x_expressions, xdot_expressions, state_symbols = generate_state_equations(diff_eq, y_order, t)
        print("✓ State equations generated")
        
        # Extract matrices
        A, B = extract_matrices(xdot_expressions, y_order)
        print("✓ A and B matrices extracted")
        
        # Create C matrix (output y = x1)
        C = np.zeros((1, y_order))
        C[0, 0] = 1
        print("✓ C matrix created")
        
        # Calculate initial conditions (simplified approach)
        X0 = np.array(Y0).reshape(-1, 1)  # For state-space: x1=y, x2=y', x3=y'', etc.
        print("✓ Initial conditions calculated")
        
        # Display results
        display_matrix_summary(y_order, A, B, C, X0)
        
        return A, B, C, X0, y_order
        
    except Exception as e:
        print(f"Error: {e}")
        return None

# Create symbolic variables (used by functions)
t = sp.symbols('t')
u = sp.Function('u')(t)
y = sp.Function('y')(t)

#need to be inputed : 

yrav = sp.Eq(
    y.diff(t,3) + 4*y.diff(t,2) - 3*y.diff(t,1)+ 5*y, 
    2*u.diff(t,2) -4*u.diff(t,1) + u
)

order = sp.ode_order(yrav, y)

A = np.zeros((order,order)) # A 3x3
B = np.zeros((order,1)) # B 3x1
C = np.zeros((1,order)) # C 1x3
X0 = np.zeros((order,1)) # X0 3x1
X = sp.Matrix(order, 1, [sp.Function(f'x{i}')(t) for i in range(order)])
Xdot = sp.Matrix(order, 1, [sp.Function(f'x{i}')(t) for i in range(order)])
#X[1,0] = y

# Example usage (can be removed)
Y0_example = [1, 3, 5]
U0_example = [2, 0]

# For testing - example equation
yrav_example = sp.Eq(
    y.diff(t,3) + 4*y.diff(t,2) - 3*y.diff(t,1)+ 5*y, 
    2*u.diff(t,2) -4*u.diff(t,1) + u
)

if __name__ == "__main__":
    print("Choose an option:")
    print("1. Interactive mode (enter your own equation)")
    print("2. Test with example equation")
    
    choice = input("Enter choice (1 or 2): ")
    
    if choice == "1":
        # Run interactive application
        results = ppp_method_application()
        if results:
            A, B, C, X0, order = results
            print("System matrices successfully generated!")
    
    elif choice == "2":
        # Run with example
        print("\nUsing example equation: y''' + 4*y'' - 3*y' + 5*y = 2*u'' - 4*u' + u")
        print("Initial conditions: Y0 = [1, 3, 5], U0 = [2, 0]")
        
        y_order = sp.ode_order(yrav_example, y)
        x_expr, xdot_expr, symbols = generate_state_equations(yrav_example, y_order, t)
        A, B = extract_matrices(xdot_expr, y_order)
        C = np.zeros((1, y_order))
        C[0, 0] = 1
        X0 = np.array(Y0_example).reshape(-1, 1)
        
        display_matrix_summary(y_order, A, B, C, X0)
    
    else:
        print("Invalid choice!")
