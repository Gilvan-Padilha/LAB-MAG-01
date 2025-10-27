from flask import Flask, render_template, request, json
import numpy as np
import plotly.figure_factory as ff
import matplotlib
matplotlib.use('Agg') # Impede o Matplotlib de tentar abrir uma GUI no servidor
import matplotlib.pyplot as plt

# --- Configuração ---
app = Flask(__name__)
k = 8.9875517923e9  # Constante de Coulomb
const_mag = 2e-7  # mu_zero / (2 * np.pi)

# --- FUNÇÕES DE CÁLCULO (Copiadas dos seus 3 projetos) ---

def calcular_campo_eletrico(cargas, x_grid, y_grid):
    Ex = np.zeros_like(x_grid, dtype=float)
    Ey = np.zeros_like(y_grid, dtype=float)
    for q, pos in cargas:
        if q == 0: continue
        dx = x_grid - pos[0]; dy = y_grid - pos[1]
        dist_sq = dx**2 + dy**2
        dist_sq[dist_sq == 0] = np.nan
        r = np.sqrt(dist_sq); magnitude = k * q / dist_sq
        Ex += magnitude * dx / r; Ey += magnitude * dy / r
    return Ex, Ey

def calcular_campo_magnetico(correntes, x_grid, y_grid):
    Bx = np.zeros_like(x_grid, dtype=float); By = np.zeros_like(y_grid, dtype=float)
    for i, pos in correntes:
        if i == 0: continue
        dx = x_grid - pos[0]; dy = y_grid - pos[1]
        dist_sq = dx**2 + dy**2
        dist_sq[dist_sq == 0] = np.nan
        magnitude_over_dist_sq = const_mag * i / dist_sq
        Bx += -magnitude_over_dist_sq * dy
        By +=  magnitude_over_dist_sq * dx
    return Bx, By

def calcular_potencial_eletrico(cargas, x_grid, y_grid):
    V = np.zeros_like(x_grid, dtype=float)
    for q, pos in cargas:
        if q == 0: continue
        dx = x_grid - pos[0]; dy = y_grid - pos[1]
        dist = np.sqrt(dx**2 + dy**2)
        dist[dist == 0] = np.nan
        V += k * q / dist
    return V

# --- ROTA 1: CAMPO ELÉTRICO (Página Principal) ---
@app.route('/', methods=['GET', 'POST'])
def index_eletrico():
    default_values = {
        'q1_val': 1e-9, 'q1_x': -0.5, 'q1_y': 0.0,
        'q2_val': -1e-9, 'q2_x': 0.5, 'q2_y': 0.0,
    }
    if request.method == 'POST':
        q1_val = float(request.form.get('q1_val') or '0'); q1_x = float(request.form.get('q1_x') or '0'); q1_y = float(request.form.get('q1_y') or '0')
        q2_val = float(request.form.get('q2_val') or '0'); q2_x = float(request.form.get('q2_x') or '0'); q2_y = float(request.form.get('q2_y') or '0')
    else:
        q1_val = default_values['q1_val']; q1_x = default_values['q1_x']; q1_y = default_values['q1_y']
        q2_val = default_values['q2_val']; q2_x = default_values['q2_x']; q2_y = default_values['q2_y']

    cargas = [{'q': q1_val, 'pos': [q1_x, q1_y]}, {'q': q2_val, 'pos': [q2_x, q2_y]}]
    streamline_paths = []
    if any(c['q'] != 0 for c in cargas):
        x_stream = np.linspace(-2.1, 2.1, 50); y_stream = np.linspace(-2.1, 2.1, 50)
        x_grid_stream, y_grid_stream = np.meshgrid(x_stream, y_stream)
        cargas_calc = [(c['q'], c['pos']) for c in cargas]
        Ex_stream, Ey_stream = calcular_campo_eletrico(cargas_calc, x_grid_stream, y_grid_stream)
        streamline_fig = ff.create_streamline(x_stream, y_stream, Ex_stream, Ey_stream, density=2, arrow_scale=0.1)
        if streamline_fig.data:
            trace = streamline_fig.data[0]; x_coords, y_coords = trace['x'], trace['y']
            current_line = []
            for x, y in zip(x_coords, y_coords):
                if x is not None and y is not None and not (np.isnan(x) or np.isnan(y)):
                    current_line.append([x, y])
                elif current_line:
                    streamline_paths.append(current_line); current_line = []
            if current_line: streamline_paths.append(current_line)

    simulation_data = {'cargas': cargas, 'streamlines': streamline_paths}
    form_data = {"q1_val": q1_val, "q1_x": q1_x, "q1_y": q1_y, "q2_val": q2_val, "q2_x": q2_x, "q2_y": q2_y}
    
    return render_template('campo_eletrico.html', 
                           simulation_data=json.dumps(simulation_data), 
                           form_data=form_data,
                           active_page='eletrico') # Para a aba ativa

# --- ROTA 2: CAMPO MAGNÉTICO ---
@app.route('/magnetico', methods=['GET', 'POST'])
def index_magnetico():
    default_values = {
        'i1_val': 5.0, 'i1_x': -0.5, 'i1_y': 0.0,
        'i2_val': -5.0, 'i2_x': 0.5, 'i2_y': 0.0,
    }
    if request.method == 'POST':
        i1_val = float(request.form.get('i1_val') or '0'); i1_x = float(request.form.get('i1_x') or '0'); i1_y = float(request.form.get('i1_y') or '0')
        i2_val = float(request.form.get('i2_val') or '0'); i2_x = float(request.form.get('i2_x') or '0'); i2_y = float(request.form.get('i2_y') or '0')
    else:
        i1_val = default_values['i1_val']; i1_x = default_values['i1_x']; i1_y = default_values['i1_y']
        i2_val = default_values['i2_val']; i2_x = default_values['i2_x']; i2_y = default_values['i2_y']

    correntes = [{'i': i1_val, 'pos': [i1_x, i1_y]}, {'i': i2_val, 'pos': [i2_x, i2_y]}]
    streamline_paths = []
    if any(c['i'] != 0 for c in correntes):
        x_stream = np.linspace(-2.1, 2.1, 50); y_stream = np.linspace(-2.1, 2.1, 50)
        x_grid_stream, y_grid_stream = np.meshgrid(x_stream, y_stream)
        correntes_calc = [(c['i'], c['pos']) for c in correntes]
        Bx_stream, By_stream = calcular_campo_magnetico(correntes_calc, x_grid_stream, y_grid_stream)
        streamline_fig = ff.create_streamline(x_stream, y_stream, Bx_stream, By_stream, density=2.5, arrow_scale=0.1)
        if streamline_fig.data:
            trace = streamline_fig.data[0]; x_coords, y_coords = trace['x'], trace['y']
            current_line = []
            for x, y in zip(x_coords, y_coords):
                if x is not None and y is not None and not (np.isnan(x) or np.isnan(y)):
                    current_line.append([x, y])
                elif current_line:
                    streamline_paths.append(current_line); current_line = []
            if current_line: streamline_paths.append(current_line)

    simulation_data = {'correntes': correntes, 'streamlines': streamline_paths}
    form_data = {"i1_val": i1_val, "i1_x": i1_x, "i1_y": i1_y, "i2_val": i2_val, "i2_x": i2_x, "i2_y": i2_y}

    return render_template('campo_magnetico.html', 
                           simulation_data=json.dumps(simulation_data), 
                           form_data=form_data,
                           active_page='magnetico') # Para a aba ativa

# --- ROTA 3: EQUIPOTENCIAL ---
@app.route('/equipotencial', methods=['GET', 'POST'])
def index_equipotencial():
    default_values = {
        'q1_val': 1e-9, 'q1_x': -0.5, 'q1_y': 0.0,
        'q2_val': -1e-9, 'q2_x': 0.5, 'q2_y': 0.0,
    }
    if request.method == 'POST':
        q1_val = float(request.form.get('q1_val') or '0'); q1_x = float(request.form.get('q1_x') or '0'); q1_y = float(request.form.get('q1_y') or '0')
        q2_val = float(request.form.get('q2_val') or '0'); q2_x = float(request.form.get('q2_x') or '0'); q2_y = float(request.form.get('q2_y') or '0')
    else:
        q1_val = default_values['q1_val']; q1_x = default_values['q1_x']; q1_y = default_values['q1_y']
        q2_val = default_values['q2_val']; q2_x = default_values['q2_x']; q2_y = default_values['q2_y']

    cargas = [{'q': q1_val, 'pos': [q1_x, q1_y]}, {'q': q2_val, 'pos': [q2_x, q2_y]}]
    equipotential_paths = []; field_vectors = []
    if any(c['q'] != 0 for c in cargas):
        cargas_calc = [(c['q'], c['pos']) for c in cargas]
        
        x_range = np.linspace(-2.1, 2.1, 100); y_range = np.linspace(-2.1, 2.1, 100)
        x_grid, y_grid = np.meshgrid(x_range, y_range)
        potential_grid = calcular_potencial_eletrico(cargas_calc, x_grid, y_grid)
        
        fig, ax = plt.subplots(); v_min = np.nanmin(potential_grid); v_max = np.nanmax(potential_grid)
        positive_levels = []; negative_levels = []
        if v_max is not np.nan and v_max > 0: positive_levels = np.logspace(np.log10(v_max*0.01), np.log10(v_max*0.9), 15)
        if v_min is not np.nan and v_min < 0: negative_levels = -np.logspace(np.log10(abs(v_min*0.01)), np.log10(abs(v_min*0.9)), 15)
        levels = sorted(list(np.concatenate((positive_levels, negative_levels, [0.0]))))
        if not levels: levels = 10
        contours = ax.contour(x_grid, y_grid, potential_grid, levels=levels, colors='gray', linewidths=0.8)
        plt.close(fig)
        for level in contours.allsegs:
            for segment in level: equipotential_paths.append(segment.tolist())
            
        x_field_range = np.linspace(-2.1, 2.1, 25); y_field_range = np.linspace(-2.1, 2.1, 25)
        x_field_grid, y_field_grid = np.meshgrid(x_field_range, y_field_range)
        Ex, Ey = calcular_campo_eletrico(cargas_calc, x_field_grid, y_field_grid)
        magnitude = np.sqrt(Ex**2 + Ey**2); magnitude[magnitude == 0] = 1
        Ex_norm = Ex / magnitude; Ey_norm = Ey / magnitude
        for i in range(len(x_field_range)):
            for j in range(len(y_field_range)):
                is_too_close = any(np.sqrt((x_field_grid[i,j]-c['pos'][0])**2 + (y_field_grid[i,j]-c['pos'][1])**2) < 0.25 for c in cargas if c['q']!=0)
                if not is_too_close and not (np.isnan(Ex_norm[i,j]) or np.isnan(Ey_norm[i,j])):
                    field_vectors.append({'x':x_field_grid[i,j], 'y':y_field_grid[i,j], 'dx':Ex_norm[i,j]*0.15, 'dy':Ey_norm[i,j]*0.15})

    simulation_data = {'cargas': cargas, 'equipotentials': equipotential_paths, 'field_vectors': field_vectors}
    form_data = {"q1_val":q1_val, "q1_x":q1_x, "q1_y":q1_y, "q2_val":q2_val, "q2_x":q2_x, "q2_y":q2_y}
    
    return render_template('equipotencial.html', 
                           simulation_data=json.dumps(simulation_data), 
                           form_data=form_data,
                           active_page='equipotencial') # Para a aba ativa

