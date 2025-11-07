# ППП Method Differential Equation Analyzer

A comprehensive tool for analyzing differential equations using the ППП Method approach, with both command-line and GUI interfaces.

## Features

- **Generalized for any order**: Works with 1st, 2nd, 3rd, 4th, ... nth order differential equations
- **Automatic matrix extraction**: Generates state-space matrices A, B, C automatically
- **Input validation**: Ensures correct number of initial conditions for equation order
- **Dual interface**: Both command-line and Qt6 GUI versions available
- **Mathematical validation**: Checks equation syntax and initial condition requirements

## Files Structure

```
TayMethod/
├── pppmethod.py          # Core functions and command-line interface
├── taylor_gui.py         # Qt6 GUI application
├── run_gui.py           # GUI launcher with dependency checking
├── setup.sh             # Installation script
├── requirements.txt     # Python dependencies
└── README.md           # This file
```

## Installation

### Option 1: Automatic Setup
```bash
./setup.sh
```

### Option 2: Manual Installation
```bash
# Activate virtual environment if available
source tay1/bin/activate

# Install dependencies
pip install PyQt6 numpy sympy
```

### Option 3: Using requirements file
```bash
pip install -r requirements.txt
```

## Usage

### Command-Line Interface
```bash
python3 pppmethod.py
```

**Features:**
- Interactive input prompts
- Example equation testing
- Formatted matrix output

**Example session:**
```
Choose an option:
1. Interactive mode (enter your own equation)
2. Test with example equation
Enter choice: 1

Enter your differential equation: y'' + 2*y' + 3*y = u' - 2*u
y(0) = 1
y'(0) = 2
u(0) = 1

=== PROCESSING ===
✓ State equations generated
✓ A and B matrices extracted
✓ C matrix created
✓ Initial conditions calculated

Matrix A (2x2):
  [   0.00,    1.00]
  [  -3.00,   -2.00]
...
```

### GUI Interface
```bash
python3 run_gui.py
```

**Features:**
- User-friendly input forms
- Real-time validation
- Scrollable results display
- Clear/reset functionality

**GUI Components:**
- **Equation Input**: Enter differential equation using standard notation
- **Initial Conditions**: Input fields for y(0), y'(0), y''(0), y'''(0)
- **Input Conditions**: Fields for u(0), u'(0), u''(0)
- **Results Display**: Formatted output showing all system matrices

## Supported Equation Format

**Input notation:**
- `y'` for first derivative
- `y''` for second derivative  
- `y'''` for third derivative
- `u'`, `u''` for input derivatives

**Examples:**
- `y'' + 2*y' + 3*y = u' - 2*u` (2nd order)
- `y''' + 4*y'' - 3*y' + 5*y = 2*u'' - 4*u' + u` (3rd order)
- `y'''' + y''' + 2*y'' - y' + y = u''' + u` (4th order)

## Mathematical Background

The application converts nth-order differential equations into state-space form:

```
dx/dt = Ax + Bu
y = Cx
```

Where:
- **x**: State vector [x₁, x₂, ..., xₙ]
- **A**: System matrix (n×n)
- **B**: Input matrix (n×1)
- **C**: Output matrix (1×n)

## Initial Conditions

For an nth-order differential equation, you must provide exactly n initial conditions:
- y(0), y'(0), y''(0), ..., y^(n-1)(0)

The application validates this requirement automatically.

## Error Handling

- **Syntax validation**: Checks equation format
- **Order validation**: Ensures correct number of initial conditions
- **Numerical validation**: Validates input values
- **Dependency checking**: Verifies required libraries are installed

## Dependencies

- **NumPy**: Numerical matrix operations
- **SymPy**: Symbolic mathematics
- **PyQt6**: GUI framework (GUI version only)

## Troubleshooting

**PyQt6 installation issues:**
```bash
# Try alternative installation
pip install --upgrade pip
pip install PyQt6
```

**Virtual environment issues:**
```bash
# Create new virtual environment
python3 -m venv tay1
source tay1/bin/activate
pip install -r requirements.txt
```

**Import errors:**
- Ensure virtual environment is activated
- Check that all dependencies are installed in the correct environment

## Development

The core mathematical functions are in `pppmethod.py`:
- `parse_differential_equation()`: Converts text to SymPy equations
- `generate_state_equations()`: Creates state-space representation
- `extract_matrices()`: Extracts A, B matrices from state equations
- `validate_initial_conditions()`: Ensures mathematical correctness

## License

MIT License - Feel free to use and modify for educational and research purposes.