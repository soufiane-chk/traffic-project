import json
import io
import base64
from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.http import require_http_methods
import sys
import os
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt

# Add parent directory to path to import LP solver modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from model import LPModel, Constraint
from engine import LPEngine
from visualization import GraphicalVisualizer


def index(request):
    """Display the main LP solver form"""
    return render(request, 'index.html')


@require_http_methods(["POST"])
def solve_problem(request):
    """Solve the LP problem and return results with visualizations"""
    try:
        data = json.loads(request.body)
        
        # Parse input
        problem_name = data.get('problem_name', 'LP Problem')
        objective_type = data.get('objective_type', 'max')
        num_variables = int(data.get('num_variables', 2))
        
        # Parse objective coefficients
        objective_coeffs = []
        for i in range(1, num_variables + 1):
            key = f'obj_coeff_{i}'
            objective_coeffs.append(float(data.get(key, 0)))
        
        # Parse constraints
        constraints_list = []
        constraints_raw = data.get('constraints', [])
        
        for constraint_data in constraints_raw:
            coeffs = [float(constraint_data.get(f'coeff_{i}', 0)) for i in range(1, num_variables + 1)]
            sense = constraint_data.get('sense', '<=')
            rhs = float(constraint_data.get('rhs', 0))
            label = constraint_data.get('label', f'Constraint {len(constraints_list) + 1}')
            
            constraint = Constraint(
                coefficients=coeffs,
                sense=sense,
                rhs=rhs,
                label=label
            )
            constraints_list.append(constraint)
        
        # Create LP model
        var_names = [f'x{i+1}' for i in range(num_variables)]
        model = LPModel(
            objective_coefficients=objective_coeffs,
            objective_type=objective_type,
            constraints=constraints_list,
            variable_names=var_names,
            problem_name=problem_name
        )
        
        # Solve using engine
        engine = LPEngine(model)
        problem_info = engine.detect_problem_type()
        solution = engine.run(verbose=False)
        
        # Generate visualization for 2D problems
        graphs = {}
        if num_variables == 2:
            try:
                viz = GraphicalVisualizer(model)
                fig = viz.plot_feasible_region_with_optimum(solution)
                graphs['feasible_region'] = fig_to_base64(fig)
                plt.close(fig)
            except:
                pass
        
        # Format solution for response
        response_data = {
            'success': True,
            'problem_info': problem_info,
            'solution': {
                'status': solution.get('status', 'OPTIMAL'),
                'objective_value': float(solution.get('optimal_value', 0)),
                'variables': {var: float(val) for var, val in zip(var_names, solution.get('optimal_solution', []))},
                'iterations': solution.get('iterations', 0),
            },
            'graphs': graphs,
        }
        
        return JsonResponse(response_data)
    
    except Exception as e:
        import traceback
        traceback.print_exc()
        return JsonResponse({
            'success': False,
            'error': str(e)
        }, status=400)


def fig_to_base64(fig):
    """Convert matplotlib figure to base64 string"""
    buffer = io.BytesIO()
    fig.savefig(buffer, format='png', bbox_inches='tight', dpi=80)
    buffer.seek(0)
    image_base64 = base64.b64encode(buffer.read()).decode()
    return f'data:image/png;base64,{image_base64}'
