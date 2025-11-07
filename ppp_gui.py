#!/usr/bin/env python3
"""
ППП Method GUI Application using Qt6
Minimal interface for differential equation analysis
"""

import sys
import numpy as np
import re
from PyQt6.QtWidgets import (QApplication, QMainWindow, QVBoxLayout, QHBoxLayout, 
                            QWidget, QLabel, QLineEdit, QPushButton, QTextEdit, 
                            QGroupBox, QFormLayout, QMessageBox, QScrollArea)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont

# Import our ппп Method functions
from pppmethod import (parse_differential_equation, generate_state_equations, 
                      extract_matrices, validate_initial_conditions)
import sympy as sp

class PPPMethodGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ППП Method Differential Equation Analyzer")
        self.setGeometry(100, 100, 900, 700)
        
        # Initialize symbolic variables
        self.t = sp.symbols('t')
        self.y = sp.Function('y')(self.t)
        self.u = sp.Function('u')(self.t)
        
        self.current_order = 0
        self.setup_ui()
        
    def setup_ui(self):
        """Setup the user interface"""
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Main layout
        main_layout = QVBoxLayout(central_widget)
        
        # Title
        title = QLabel("ППП Method Differential Equation Analyzer")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setFont(QFont("Arial", 16, QFont.Weight.Bold))
        main_layout.addWidget(title)
        
        # Input section
        input_group = self.create_input_section()
        main_layout.addWidget(input_group)
        
        # Control buttons
        button_layout = QHBoxLayout()
        
        self.analyze_btn = QPushButton("Analyze System")
        self.analyze_btn.clicked.connect(self.analyze_system)
        self.analyze_btn.setStyleSheet("QPushButton { background-color: #15610B; color: white; font-weight: bold; padding: 10px; }")
        
        self.clear_btn = QPushButton("Clear All")
        self.clear_btn.clicked.connect(self.clear_all)
        self.clear_btn.setStyleSheet("QPushButton { background-color: #610B2D; color: white; font-weight: bold; padding: 10px; }")
        
        button_layout.addWidget(self.analyze_btn)
        button_layout.addWidget(self.clear_btn)
        main_layout.addLayout(button_layout)
        
        # Results section
        results_group = self.create_results_section()
        main_layout.addWidget(results_group)
        
    def create_input_section(self):
        """Create the input section of the GUI"""
        group = QGroupBox("Input Parameters")
        self.input_layout = QFormLayout()
        
        # Differential equation input
        self.eq_input = QLineEdit()
        self.eq_input.setPlaceholderText("e.g., 2y'' + 3y' + y = u' - 2u")
        self.eq_input.textChanged.connect(self.on_equation_changed)
        self.input_layout.addRow("Differential Equation:", self.eq_input)
        
        # Button to parse equation and create fields
        self.parse_btn = QPushButton("Parse Equation & Create Input Fields")
        self.parse_btn.clicked.connect(self.parse_and_create_fields)
        self.parse_btn.setStyleSheet("QPushButton { background-color: #0B2561; color: white; font-weight: bold; padding: 8px; }")
        self.input_layout.addRow(self.parse_btn)
        
        # Containers for dynamic fields
        self.y_inputs = []
        self.u_inputs = []
        self.y_labels = []
        self.u_labels = []
        
        # Information label
        self.info_label = QLabel("Enter equation and click 'Parse Equation' to create input fields")
        self.info_label.setStyleSheet("QLabel { color: #666; font-style: italic; }")
        self.input_layout.addRow(self.info_label)
        
        group.setLayout(self.input_layout)
        return group
    
    def on_equation_changed(self):
        """Handle equation text changes"""
        self.clear_dynamic_fields()
        
    def parse_and_create_fields(self):
        """Parse equation and create appropriate input fields"""
        try:
            eq_text = self.eq_input.text().strip()
            if not eq_text:
                self.show_error("Please enter a differential equation")
                return
                
            # Parse equation to get orders
            diff_eq = parse_differential_equation(eq_text)
            y_order = sp.ode_order(diff_eq, self.y)
            
            # Find highest derivative order of u
            u_derivs = []
            # Also check if u appears without derivatives
            has_u_without_deriv = False
            
            # Look for derivative atoms specifically
            for atom in diff_eq.atoms(sp.Derivative):
                if atom.expr == self.u:
                    # More robust derivative order detection
                    if len(atom.args) > 1:
                        # Check if it's in the form (t, n) where n is the order
                        if isinstance(atom.args[1], (tuple, sp.Tuple)) and len(atom.args[1]) == 2:
                            u_derivs.append(atom.args[1][1])
                        # Check if it's multiple t arguments indicating order
                        else:
                            # Count how many times t appears as derivative variable
                            deriv_count = 0
                            for arg in atom.args[1:]:
                                if arg == self.t:
                                    deriv_count += 1
                            if deriv_count > 0:
                                u_derivs.append(deriv_count)
                    else:
                        u_derivs.append(1)
            
            # Check if u appears without derivatives - need to check for function atoms
            for atom in diff_eq.atoms(sp.Function):
                if atom == self.u:
                    has_u_without_deriv = True
                    break
            
            # If u appears without derivatives, that's order 0
            if has_u_without_deriv:
                u_derivs.append(0)
                
            u_order = max(u_derivs) if u_derivs else -1  # -1 if no u terms found
            
            self.create_dynamic_fields(y_order, u_order)
            self.current_order = y_order
            
            if u_order >= 0:
                num_u_conditions = max(1, u_order)
                self.info_label.setText(f"Equation parsed! y order: {y_order}, u order: {u_order}. Enter {y_order} initial conditions for y and {num_u_conditions} for u.")
            else:
                self.info_label.setText(f"Equation parsed! y order: {y_order}, no u terms. Enter {y_order} initial conditions for y.")
            
        except Exception as e:
            self.show_error(f"Error parsing equation: {str(e)}")
    
    def clear_dynamic_fields(self):
        """Clear all dynamically created input fields"""
        # Remove widgets stored in labels (which are now group boxes)
        for widget in self.y_labels + self.u_labels:
            if widget.parent():
                widget.parent().deleteLater()
            else:
                widget.deleteLater()
            
        # Clear lists
        self.y_inputs.clear()
        self.u_inputs.clear()
        self.y_labels.clear()
        self.u_labels.clear()
    
    def create_dynamic_fields(self, y_order, u_order):
        """Create input fields based on equation orders with side-by-side layout"""
        self.clear_dynamic_fields()
        
        # Create horizontal layout for side-by-side initial conditions
        h_layout = QHBoxLayout()
        
        # Left side: y initial conditions
        y_group = QGroupBox(f"Initial Conditions for y (need {y_order} conditions)")
        y_group.setFont(QFont("Arial", 10, QFont.Weight.Bold))
        y_form_layout = QFormLayout()
        
        # Create y input fields - need y_order conditions: y(0), y'(0), ..., y^(n-1)(0)
        for i in range(y_order):
            input_field = QLineEdit()
            if i == 0:
                label_text = "y(0) ="
                placeholder = "y(0)"
            else:
                deriv_notation = "'" * i
                label_text = f"y{deriv_notation}(0) ="
                placeholder = f"y{deriv_notation}(0)"
            
            input_field.setPlaceholderText(placeholder)
            y_form_layout.addRow(label_text, input_field)
            self.y_inputs.append(input_field)
        
        y_group.setLayout(y_form_layout)
        h_layout.addWidget(y_group)
        
        # Right side: u initial conditions if u appears in equation
        if u_order >= 0:
            # For u with highest derivative order u_order, we need u_order initial conditions
            # u(0), u'(0), ..., u^(u_order-1)(0)
            # Special case: if u_order is 0 (just u without derivatives), we still need u(0)
            num_u_conditions = max(1, u_order) if u_order >= 0 else 0
            u_group = QGroupBox(f"Initial Conditions for u (need {num_u_conditions} conditions)")
            u_group.setFont(QFont("Arial", 10, QFont.Weight.Bold))
            u_form_layout = QFormLayout()
            
            # Create u input fields
            for i in range(num_u_conditions):
                input_field = QLineEdit()
                if i == 0:
                    label_text = "u(0) ="
                    placeholder = "u(0)"
                else:
                    deriv_notation = "'" * i
                    label_text = f"u{deriv_notation}(0) ="
                    placeholder = f"u{deriv_notation}(0)"
                
                input_field.setPlaceholderText(placeholder)
                u_form_layout.addRow(label_text, input_field)
                self.u_inputs.append(input_field)
            
            u_group.setLayout(u_form_layout)
            h_layout.addWidget(u_group)
        else:
            # Add empty space if no u terms
            h_layout.addStretch()
        
        # Add the horizontal layout to the main input layout
        # Create a widget to contain the horizontal layout
        container_widget = QWidget()
        container_widget.setLayout(h_layout)
        self.input_layout.addRow(container_widget)
        
        # Store references for cleanup
        self.y_labels.append(y_group)
        if u_order >= 0:
            self.u_labels.append(u_group)
        
    def create_results_section(self):
        """Create the results section of the GUI"""
        group = QGroupBox("Analysis Results")
        layout = QVBoxLayout()
        
        # Create scrollable text area for results
        scroll = QScrollArea()
        self.results_text = QTextEdit()
        self.results_text.setFont(QFont("Courier", 10))
        self.results_text.setReadOnly(True)
        scroll.setWidget(self.results_text)
        scroll.setWidgetResizable(True)
        
        layout.addWidget(scroll)
        group.setLayout(layout)
        return group
        
    def get_initial_conditions(self, order):
        """Get initial conditions from dynamic input fields"""
        Y0 = []
        
        if len(self.y_inputs) != order:
            raise ValueError(f"Expected {order} y initial condition fields, found {len(self.y_inputs)}")
        
        for i in range(order):
            if i < len(self.y_inputs) and self.y_inputs[i].text().strip():
                try:
                    value = float(self.y_inputs[i].text())
                    Y0.append(value)
                except ValueError:
                    raise ValueError(f"Invalid value for y^({i})(0): {self.y_inputs[i].text()}")
            else:
                raise ValueError(f"Missing initial condition y^({i})(0)")
                
        return Y0
        
    def get_input_conditions(self):
        """Get input initial conditions from dynamic fields"""
        U0 = []
        
        if not self.u_inputs:
            raise ValueError("No input condition fields available. Parse equation first.")
        
        # At least u(0) is required
        if not self.u_inputs[0].text().strip():
            raise ValueError("u(0) is required")
            
        for i, input_field in enumerate(self.u_inputs):
            if input_field.text().strip():
                try:
                    value = float(input_field.text())
                    U0.append(value)
                except ValueError:
                    raise ValueError(f"Invalid value for u^({i})(0): {input_field.text()}")
            else:
                break  # Stop at first empty field
                
        return U0
        
    def analyze_system(self):
        """Main analysis function"""
        try:
            # Clear previous results
            self.results_text.clear()
            
            # Check if fields have been created
            if not self.y_inputs:
                raise ValueError("Please parse the equation first to create input fields")
            
            # Get and validate inputs
            eq_text = self.eq_input.text().strip()
            if not eq_text:
                raise ValueError("Please enter a differential equation")
                
            # Parse equation
            self.results_text.append("=== PARSING ===")
            diff_eq = parse_differential_equation(eq_text)
            self.results_text.append(f"Parsed equation: {diff_eq}")
            
            # Get order
            order = sp.ode_order(diff_eq, self.y)
            self.results_text.append(f"Detected order: {order}")
            
            # Get initial conditions
            Y0 = self.get_initial_conditions(order)
            U0 = self.get_input_conditions()
            
            self.results_text.append(f"Initial conditions Y0: {Y0}")
            self.results_text.append(f"Input conditions U0: {U0}")
            
            # Validate
            validate_initial_conditions(order, Y0)
            
            # Generate system
            self.results_text.append("\n=== PROCESSING ===")
            x_expressions, xdot_expressions, state_symbols = generate_state_equations(diff_eq, order, self.t)
            self.results_text.append("✓ State equations generated")
            
            # Extract matrices
            A, B = extract_matrices(xdot_expressions, order)
            self.results_text.append("✓ A and B matrices extracted")
            
            # Create C matrix
            C = np.zeros((1, order))
            C[0, 0] = 1
            self.results_text.append("✓ C matrix created")
            
            # Initial conditions (simplified)
            X0 = np.array(Y0).reshape(-1, 1)
            self.results_text.append("✓ Initial conditions calculated")
            
            # Display results
            self.display_matrices(order, A, B, C, X0)
            
        except Exception as e:
            self.show_error(f"Error: {str(e)}")
            
    def display_matrices(self, order, A, B, C, X0):
        """Display the system matrices in a formatted way"""
        self.results_text.append("\n" + "="*50)
        self.results_text.append("ППП METHOD SYSTEM SUMMARY")
        self.results_text.append("="*50)
        self.results_text.append(f"System Order: {order}")
        self.results_text.append(f"State Variables: x1, x2, ..., x{order}")
        self.results_text.append("State-Space Form: dx/dt = Ax + Bu")
        self.results_text.append("Output Equation: y = Cx")
        self.results_text.append("")
        
        # Matrix A
        self.results_text.append(f"Matrix A ({order}x{order}):")
        for i in range(order):
            row_str = "  ["
            for j in range(order):
                row_str += f"{int(A[i,j]):4d}"
                if j < order-1:
                    row_str += " "
            row_str += "]"
            self.results_text.append(row_str)
        self.results_text.append("")
        
        # Matrix B
        self.results_text.append(f"Matrix B ({order}x1):")
        for i in range(order):
            self.results_text.append(f"  [{int(B[i,0]):4d}]")
        self.results_text.append("")
        
        # Matrix C
        self.results_text.append(f"Matrix C (1x{order}):")
        row_str = "  ["
        for j in range(order):
            row_str += f"{int(C[0,j]):4d}"
            if j < order-1:
                row_str += " "
        row_str += "]"
        self.results_text.append(row_str)
        self.results_text.append("")
        
        # Initial conditions
        self.results_text.append("Initial Conditions X0:")
        for i in range(order):
            self.results_text.append(f"  x{i+1}(0) = {int(X0[i,0]):4d}")
        self.results_text.append("")
        
        self.results_text.append("System is ready for ППП Method implementation!")
        
    def clear_all(self):
        """Clear all input fields and results"""
        self.eq_input.clear()
        self.results_text.clear()
        self.clear_dynamic_fields()
        self.info_label.setText("Enter equation and click 'Parse Equation' to create input fields")
        self.current_order = 0
        
    def show_error(self, message):
        """Show error message"""
        self.results_text.append(f"\n❌ {message}")
        QMessageBox.critical(self, "Error", message)

def main():
    """Main application entry point"""
    app = QApplication(sys.argv)
    
    # Set application style
    app.setStyle('Fusion')
    
    # Create and show main window
    window = PPPMethodGUI()
    window.show()
    
    # Run application
    sys.exit(app.exec())

if __name__ == "__main__":
    main()