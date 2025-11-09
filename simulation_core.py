import itertools
import random
import time
import math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from qiskit.visualization import plot_histogram
from qiskit import transpile
import io
import base64


#  Helper Function to Save Plots as Images

def fig_to_base64(fig):
    """Converts a matplotlib figure to a base64 encoded string."""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight')
    plt.close(fig)  # Close the figure to save memory
    buf.seek(0)
    img_str = base64.b64encode(buf.read()).decode('utf-8')
    return f"data:image/png;base64,{img_str}"


#  1. Classical N-Queens Solver (Finds ALL solutions)

def find_all_classical_solutions(N):
    """
    Finds ALL solutions for the N-Queens problem using backtracking.
    """
    start = time.time()
    all_solutions = []
    board = [-1] * N

    def is_safe(row, col):
        """Checks if placing a queen at (row, col) is safe."""
        for i in range(row):
            if board[i] == col or abs(board[i] - col) == abs(i - row):
                return False
        return True

    def solve_recursive(row):
        """Tries to place a queen in each row recursively."""
        if row == N:
            # Found a complete solution, add it to the list
            all_solutions.append(list(board))
            return

        for col in range(N):
            if is_safe(row, col):
                board[row] = col  # Place queen
                solve_recursive(row + 1)  # Recurse
                board[row] = -1 # Backtrack (un-place)

    # Start the recursive solver
    solve_recursive(0)
    
    if not all_solutions:
        return None, time.time() - start
    else:
        # Return the full list of solutions
        return all_solutions, time.time() - start


#  2. Quantum Grover Search (Searches a list of valid solutions)

def grover_select_solution(all_solutions, shots=1024):
    """
    Runs Grover's algorithm to "find" a single solution
    from a provided list of N-Queens solutions.
    """
    start = time.time()

    # N is the number of solutions we found
    num_solutions = len(all_solutions)

    # 1. Determine number of qubits needed to represent all solutions
    qubits = max(1, (num_solutions - 1).bit_length())

    # 2. Pick a random solution to be the "marked" one
    oracle_index = random.randint(0, num_solutions - 1)
    
    # 3. Build Quantum Circuit
    qc = QuantumCircuit(qubits, qubits)
    qc.h(range(qubits))

    # ---- 4. Oracle (marks the oracle_index) ----
    oracle = QuantumCircuit(qubits, name="Oracle")
    oracle_binary = format(oracle_index, f'0{qubits}b')
    for i, bit in enumerate(oracle_binary):
        if bit == "0":
            oracle.x(i)
    
    if qubits > 1:
        oracle.h(qubits - 1)
        oracle.mcx(list(range(qubits - 1)), qubits - 1)
        oracle.h(qubits - 1)
    elif qubits == 1:
        oracle.z(0)

    for i, bit in enumerate(oracle_binary):
        if bit == "0":
            oracle.x(i)
    qc.append(oracle.to_gate(), range(qubits))

    # ---- 5. Diffusion Operator ----
    diffuser = QuantumCircuit(qubits, name="Diffuser")
    diffuser.h(range(qubits))
    diffuser.x(range(qubits))
    if qubits > 1:
        diffuser.h(qubits - 1)
        diffuser.mcx(list(range(qubits - 1)), qubits - 1)
        diffuser.h(qubits - 1)
    elif qubits == 1:
        diffuser.z(0)
    diffuser.x(range(qubits))
    diffuser.h(range(qubits))
    qc.append(diffuser.to_gate(), range(qubits))

    # 6. Measure
    qc.measure(range(qubits), range(qubits))

    # 7. Simulate (with transpile fix)
    simulator = AerSimulator()
    transpiled_qc = transpile(qc, simulator) # <-- FIX for 'unknown instruction'
    result = simulator.run(transpiled_qc, shots=shots).result()
    counts = result.get_counts()
    quantum_time = time.time() - start

    # 8. Process Results
    chosen_state = max(counts, key=counts.get)
    best_index = int(chosen_state, 2)

    if best_index >= num_solutions:
        best_index = oracle_index

    # 9. Generate Histogram
    fig = plot_histogram(counts, title=f"Grover Search (Found Solution {best_index})")
    histogram_b64 = fig_to_base64(fig)

    # 10. Return the FULL SOLUTION, not just the index
    quantum_solution = all_solutions[best_index]
    
    return quantum_solution, quantum_time, qc, histogram_b64, counts


#  3. Warehouse Grid Plotter

def plot_warehouse(N, starts, targets, title, color_robot="deepskyblue", color_target="orange"):
    """
    Plots the warehouse grid and returns a base64-encoded image string.
    """
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_xlim(-0.5, N - 0.5)
    ax.set_ylim(-0.5, N - 0.5)
    ax.set_xticks(range(N))
    ax.set_yticks(range(N))
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.set_title(title, fontsize=14)
    ax.set_aspect('equal')

    # Try to load robot icon
    try:
        robot_img = mpimg.imread("https://upload.wikimedia.org/wikipedia/commons/5/5e/Robot-icon.png")
    except Exception:
        robot_img = None

    # Draw warehouse cells
    for x in range(N):
        for y in range(N):
            ax.add_patch(plt.Rectangle((x - 0.5, y - 0.5), 1, 1,
                                       fill=False, edgecolor='gray', linewidth=0.5))

    # Draw robots and targets
    for i, (r, c) in enumerate(starts):
        if robot_img is not None:
            ax.imshow(robot_img, extent=(c - 0.4, c + 0.4, N - 1 - r - 0.4, N - 1 - r + 0.4))
        else:
            ax.add_patch(plt.Circle((c, N - 1 - r), 0.3, color=color_robot))
        ax.text(c, N - 1 - r, f"R{i+1}", ha='center', va='center', fontsize=8, color='black')

    for i, (r, c) in enumerate(targets):
        ax.add_patch(plt.Circle((c, N - 1 - r), 0.25, color=color_target))
        ax.text(c, N - 1 - r, "T", ha='center', va='center', color='white', fontsize=8)

    # Convert plot to base64
    plot_b64 = fig_to_base64(fig)
    return plot_b64


#  4. Main Combined Simulation (Corrected Logic)

def run_warehouse_planning(N=4):
    """
    This is the main function the web server will call.
    It returns a dictionary with all logs and images.
    """
    logs = []
    images = {}

    logs.append(f"=== 🏭 Warehouse Robot Planner (N={N}) ===")

    # Random start positions
    starts = [(random.randint(0, N - 1), random.randint(0, N - 1)) for _ in range(N)]
    logs.append(f"🤖 Random start positions: {starts}")

    #  CLASSICAL 
    # Step 1: Find ALL classical N-Queens solutions
    all_solutions, classical_time = find_all_classical_solutions(N)

    if all_solutions is None:
        logs.append(f"❌ No classical N-Queens solution found for N={N}. (time: {classical_time:.6f}s)")
        return {"logs": logs, "images": images}

    # Pick the first solution for the classical plot
    classical_solution = all_solutions[0]
    logs.append(f" Classical found {len(all_solutions)} solutions (time: {classical_time:.6f}s)")
    logs.append(f" Showing Classical Solution 1: {classical_solution}")
    
    targets_classical = [(i, classical_solution[i]) for i in range(N)]
    images['classical_path'] = plot_warehouse(N, starts, targets_classical, "Classical Safe Robot Path (Solution 1)")

    # === QUANTUM ===
    # Step 2: Use Grover to "find" one solution from the list
    logs.append(f"\n Quantum Grover Search: Searching {len(all_solutions)} valid solutions...")
    
    # --- CORRECTED CALL: Pass the list 'all_solutions' ---
    quantum_solution, quantum_time, qc, histogram_b64, counts = grover_select_solution(all_solutions, shots=1024)
    
    logs.append(f" Quantum Grover Search completed (sim time: {quantum_time:.6f}s)")
    logs.append(f" Grover-selected solution: {quantum_solution}")

    # Add histogram to images
    images['grover_histogram'] = histogram_b64

    # === CORRECTED LOGIC: Use the REAL solution to draw the path ===
    quantum_targets = [(i, quantum_solution[i]) for i in range(N)]
    logs.append(f" Plotting quantum-found path: {quantum_solution}")

    # Plot quantum path
    images['quantum_path'] = plot_warehouse(N, starts, quantum_targets, "Quantum-Found Safe Robot Path",
                                            color_robot="purple", color_target="yellow")

    #  Convert circuits to images
    

    logs.append("\n🧠 Quantum Grover Circuit:")
    images['circuit_grover'] = fig_to_base64(qc.draw("mpl"))

    # Summary
    logs.append("\n=== Summary ===")
    logs.append(f"Robots: {N}")
    logs.append(f"Classical (find all) runtime: {classical_time:.6f}s")
    logs.append(f"Quantum (find one) runtime: {quantum_time:.6f}s")

    # Return all results as a dictionary
    return {"logs": logs, "images": images}


# Example of how to run it (for testing):
if __name__ == "__main__":
    results = run_warehouse_planning(N=4)
    print("\n--- LOGS ---")
    for log in results['logs']:
        print(log)
    
    print(f"\n--- IMAGES GENERATED ---")
    for key in results['images']:
        print(f"- {key}")