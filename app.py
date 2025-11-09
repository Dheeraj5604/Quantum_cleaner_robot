from flask import Flask, render_template, request, jsonify
import simulation_core

app = Flask(__name__)

@app.route('/')
def index():
    """Serves the main HTML page."""
    return render_template('index.html')

@app.route('/run_simulation')
def run_simulation():
    """Runs the simulation and returns data as JSON."""
    
    # Get 'N' from the URL query (e.g., /run_simulation?N=4)
    n_str = request.args.get('N', '4')
    try:
        N = int(n_str)
        if N < 4:
            N = 4 # Enforce minimum N=4 as in your original code
    except ValueError:
        N = 4

    # Run your main simulation function
    # It now returns a dictionary of results
    try:
        results = simulation_core.run_warehouse_planning(N)
        return jsonify(results)
    except Exception as e:
        # Send a proper error message to the frontend
        return jsonify(error=str(e)), 500

if __name__ == '__main__':
    app.run(debug=True)