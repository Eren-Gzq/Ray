import os
import sys
import subprocess
import tkinter as tk
from tkinter import ttk, filedialog

def parse_menu_choice(s):
    try:
        v = int(s.strip())
        return v
    except Exception:
        return None

def run_script(script, args):
    cmd = [sys.executable, os.path.join(os.getcwd(), script)] + args
    try:
        subprocess.Popen(cmd, cwd=os.getcwd())
    except Exception:
        pass

def build_visual_tab(root):
    tab = ttk.Frame(root)

    cl_dir = tk.StringVar(value=os.path.join(os.getcwd(), '2_clustered'))
    bg_dir = tk.StringVar(value=os.path.join(os.getcwd(), '2_filtered'))
    fps = tk.StringVar(value='10')
    fast = tk.BooleanVar(value=False)

    csv_dir = tk.StringVar(value=os.path.join(os.getcwd(), '2_filtered'))
    csv_fps = tk.StringVar(value='10')

    def browse_dir(var):
        d = filedialog.askdirectory(initialdir=os.getcwd())
        if d:
            var.set(d)

    frm1 = ttk.LabelFrame(tab, text='聚类 + 房间线框可视化')
    ttk.Label(frm1, text='聚类目录').grid(row=0, column=0, sticky='w')
    ttk.Entry(frm1, textvariable=cl_dir, width=50).grid(row=0, column=1, padx=5)
    ttk.Button(frm1, text='选择', command=lambda: browse_dir(cl_dir)).grid(row=0, column=2)
    ttk.Label(frm1, text='背景目录').grid(row=1, column=0, sticky='w')
    ttk.Entry(frm1, textvariable=bg_dir, width=50).grid(row=1, column=1, padx=5)
    ttk.Button(frm1, text='选择', command=lambda: browse_dir(bg_dir)).grid(row=1, column=2)
    ttk.Label(frm1, text='帧率').grid(row=2, column=0, sticky='w')
    ttk.Entry(frm1, textvariable=fps, width=10).grid(row=2, column=1, sticky='w')
    ttk.Checkbutton(frm1, text='加速模式', variable=fast).grid(row=2, column=2, sticky='w')
    ttk.Button(frm1, text='运行', command=lambda: run_script('visualize_clusters_roombox.py', ['--dir', cl_dir.get(), '--background_dir', bg_dir.get(), '--fps', fps.get(), '--fast_mode', 'true' if fast.get() else 'false'])).grid(row=3, column=0, pady=5)
    frm1.grid(row=0, column=0, padx=10, pady=10, sticky='ew')

    frm2 = ttk.LabelFrame(tab, text='聚类 + 补回房间点云(旧版)')
    ttk.Label(frm2, text='聚类目录').grid(row=0, column=0, sticky='w')
    ttk.Entry(frm2, textvariable=cl_dir, width=50).grid(row=0, column=1, padx=5)
    ttk.Button(frm2, text='选择', command=lambda: browse_dir(cl_dir)).grid(row=0, column=2)
    ttk.Label(frm2, text='背景目录').grid(row=1, column=0, sticky='w')
    ttk.Entry(frm2, textvariable=bg_dir, width=50).grid(row=1, column=1, padx=5)
    ttk.Button(frm2, text='选择', command=lambda: browse_dir(bg_dir)).grid(row=1, column=2)
    ttk.Label(frm2, text='帧率').grid(row=2, column=0, sticky='w')
    ttk.Entry(frm2, textvariable=fps, width=10).grid(row=2, column=1, sticky='w')
    ttk.Checkbutton(frm2, text='加速模式', variable=fast).grid(row=2, column=2, sticky='w')
    ttk.Button(frm2, text='运行', command=lambda: run_script('visualize_clusters2.py', ['--dir', cl_dir.get(), '--background_dir', bg_dir.get(), '--fps', fps.get(), '--fast_mode', 'true' if fast.get() else 'false'])).grid(row=3, column=0, pady=5)
    frm2.grid(row=1, column=0, padx=10, pady=10, sticky='ew')

    frm3 = ttk.LabelFrame(tab, text='普通 CSV 可视化')
    ttk.Label(frm3, text='目录').grid(row=0, column=0, sticky='w')
    ttk.Entry(frm3, textvariable=csv_dir, width=50).grid(row=0, column=1, padx=5)
    ttk.Button(frm3, text='选择', command=lambda: browse_dir(csv_dir)).grid(row=0, column=2)
    ttk.Label(frm3, text='帧率').grid(row=1, column=0, sticky='w')
    ttk.Entry(frm3, textvariable=csv_fps, width=10).grid(row=1, column=1, sticky='w')
    ttk.Button(frm3, text='运行', command=lambda: run_script('visualize_csv.py', ['--dir', csv_dir.get(), '--fps', csv_fps.get()])).grid(row=2, column=0, pady=5)
    frm3.grid(row=2, column=0, padx=10, pady=10, sticky='ew')

    for f in (frm1, frm2, frm3):
        for i in range(3):
            f.columnconfigure(i, weight=1)

    return tab

def build_pipeline_tab(root):
    tab = ttk.Frame(root)
    in_dir = tk.StringVar(value=os.path.join(os.getcwd(), '7'))
    work_dir = tk.StringVar(value='')
    cfg_path = tk.StringVar(value='')
    resume = tk.BooleanVar(value=False)
    visualize = tk.BooleanVar(value=True)
    fps = tk.StringVar(value='10')
    roi = tk.StringVar(value='')
    enable_sor = tk.BooleanVar(value=True)
    enable_walls = tk.BooleanVar(value=True)
    enable_ground = tk.BooleanVar(value=True)
    enable_voxel = tk.BooleanVar(value=True)
    enable_roi = tk.BooleanVar(value=False)
    
    cl_voxel = tk.StringVar(value='0.05')
    min_pts = tk.StringVar(value='10')
    eps = tk.StringVar(value='0.4')
    
    fall_drop = tk.StringVar(value='0.5')
    loiter_frames = tk.StringVar(value='50')
    chase_speed = tk.StringVar(value='1.5')
    fight_var = tk.StringVar(value='1.5')
    
    # Point Size Control
    point_size_var = tk.StringVar(value='2.0')
    
    # New Options
    radar_inverted = tk.BooleanVar(value=False)
    show_background = tk.BooleanVar(value=False)
    cluster_method = tk.StringVar(value='dbscan')
    enable_kalman = tk.BooleanVar(value=True)
    viz_mode = tk.IntVar(value=5)

    def browse_dir(var):
        d = filedialog.askdirectory(initialdir=os.getcwd())
        if d:
            var.set(d)

    def browse_file(var):
        f = filedialog.askopenfilename(initialdir=os.getcwd(), filetypes=[('JSON','*.json'), ('All','*.*')])
        if f:
            var.set(f)

    ttk.Label(tab, text='输入目录').grid(row=0, column=0, sticky='w')
    ttk.Entry(tab, textvariable=in_dir, width=50).grid(row=0, column=1, padx=5)
    ttk.Button(tab, text='选择', command=lambda: browse_dir(in_dir)).grid(row=0, column=2)

    ttk.Label(tab, text='工作目录').grid(row=1, column=0, sticky='w')
    ttk.Entry(tab, textvariable=work_dir, width=50).grid(row=1, column=1, padx=5)
    ttk.Button(tab, text='选择', command=lambda: browse_dir(work_dir)).grid(row=1, column=2)

    ttk.Label(tab, text='配置文件').grid(row=2, column=0, sticky='w')
    ttk.Entry(tab, textvariable=cfg_path, width=50).grid(row=2, column=1, padx=5)
    ttk.Button(tab, text='选择', command=lambda: browse_file(cfg_path)).grid(row=2, column=2)

    ttk.Checkbutton(tab, text='断点续跑', variable=resume).grid(row=3, column=0, sticky='w')
    
    # Installation & View Settings
    i_frame = ttk.LabelFrame(tab, text="安装与视角设置")
    i_frame.grid(row=4, column=0, columnspan=3, sticky='ew', pady=5)
    ttk.Checkbutton(i_frame, text='雷达倒置安装(Z轴反转)', variable=radar_inverted).grid(row=0, column=0, sticky='w')
    ttk.Checkbutton(i_frame, text='显示背景点云(灰色)', variable=show_background).grid(row=0, column=1, sticky='w')
    
    f_frame = ttk.LabelFrame(tab, text="过滤与聚类设置")
    f_frame.grid(row=5, column=0, columnspan=3, sticky='ew', pady=5)
    
    ttk.Checkbutton(f_frame, text='启用ROI过滤', variable=enable_roi).grid(row=0, column=0, sticky='w')
    ttk.Entry(f_frame, textvariable=roi, width=20).grid(row=0, column=1, sticky='w')
    ttk.Label(f_frame, text='(x1,x2,y1,y2,z1,z2)').grid(row=0, column=2, sticky='w')
    
    ttk.Checkbutton(f_frame, text='启用体素滤波', variable=enable_voxel).grid(row=1, column=0, sticky='w')
    ttk.Entry(f_frame, textvariable=cl_voxel, width=10).grid(row=1, column=1, sticky='w')
    ttk.Label(f_frame, text='体素大小').grid(row=1, column=2, sticky='w')

    ttk.Label(f_frame, text='聚类MinPts').grid(row=2, column=0, sticky='w')
    ttk.Entry(f_frame, textvariable=min_pts, width=10).grid(row=2, column=1, sticky='w')
    
    # Clustering Method
    ttk.Label(f_frame, text='聚类方法').grid(row=2, column=2, sticky='w')
    ttk.Combobox(f_frame, textvariable=cluster_method, values=['dbscan', 'hdbscan'], width=10).grid(row=2, column=3, sticky='w')
    
    # Eps Control (Always visible or tied to DBSCAN)
    ttk.Label(f_frame, text='DBSCAN半径').grid(row=2, column=4, sticky='w')
    ttk.Entry(f_frame, textvariable=eps, width=10).grid(row=2, column=5, sticky='w')

    ttk.Checkbutton(f_frame, text='统计滤波(SOR)', variable=enable_sor).grid(row=3, column=0, sticky='w')
    ttk.Checkbutton(f_frame, text='去除墙体', variable=enable_walls).grid(row=3, column=1, sticky='w')
    ttk.Checkbutton(f_frame, text='去除地面', variable=enable_ground).grid(row=3, column=2, sticky='w')
    # Removed remove_table

    a_frame = ttk.LabelFrame(tab, text="行为预警与追踪设置")
    a_frame.grid(row=6, column=0, columnspan=3, sticky='ew', pady=5)

    ttk.Label(a_frame, text='摔倒比例').grid(row=0, column=0, sticky='w')
    ttk.Entry(a_frame, textvariable=fall_drop, width=10).grid(row=0, column=1, sticky='w')
    ttk.Label(a_frame, text='逗留帧数').grid(row=0, column=2, sticky='w')
    ttk.Entry(a_frame, textvariable=loiter_frames, width=10).grid(row=0, column=3, sticky='w')
    ttk.Label(a_frame, text='追逐速度').grid(row=1, column=0, sticky='w')
    ttk.Entry(a_frame, textvariable=chase_speed, width=10).grid(row=1, column=1, sticky='w')
    ttk.Label(a_frame, text='斗殴波动').grid(row=1, column=2, sticky='w')
    ttk.Entry(a_frame, textvariable=fight_var, width=10).grid(row=1, column=3, sticky='w')
    ttk.Checkbutton(a_frame, text='启用卡尔曼预测', variable=enable_kalman).grid(row=2, column=0, columnspan=2, sticky='w')

    v_frame = ttk.LabelFrame(tab, text="实时可视化控制")
    v_frame.grid(row=7, column=0, columnspan=3, sticky='ew', pady=5)
    
    ttk.Checkbutton(v_frame, text='开启可视化', variable=visualize).grid(row=0, column=0, sticky='w')
    ttk.Label(v_frame, text='帧率').grid(row=0, column=1, sticky='w')
    ttk.Entry(v_frame, textvariable=fps, width=10).grid(row=0, column=2, sticky='w')
    ttk.Label(v_frame, text='点云大小').grid(row=0, column=3, sticky='w')
    ttk.Combobox(v_frame, textvariable=point_size_var, values=['1.0', '2.0', '3.0', '4.0', '5.0'], width=5).grid(row=0, column=4, sticky='w')
    
    ttk.Label(v_frame, text='播放模式:').grid(row=1, column=0, sticky='w')
    # Use Radiobuttons for Modes
    modes = [
        ("原始点云", 1),
        ("过滤后", 2),
        ("去背景", 3),
        ("聚类效果", 4),
        ("最终预警", 5)
    ]
    for i, (txt, val) in enumerate(modes):
        ttk.Radiobutton(v_frame, text=txt, variable=viz_mode, value=val).grid(row=1, column=1+i, sticky='w')
    
    ttk.Label(v_frame, text="(提示: 播放中按空格键暂停)").grid(row=2, column=0, columnspan=3, sticky='w')

    ttk.Button(tab, text='运行', command=lambda: run_script('pcproc_app.py', [
        '--input_dir', in_dir.get(),
        '--enable_sor', 'true' if enable_sor.get() else 'false',
        '--enable_walls', 'true' if enable_walls.get() else 'false',
        '--enable_ground', 'true' if enable_ground.get() else 'false',
        # Removed remove_table
        '--enable_voxel_filter', 'true' if enable_voxel.get() else 'false',
        '--enable_roi_filter', 'true' if enable_roi.get() else 'false',
        '--cluster_voxel_size', cl_voxel.get(),
        '--cluster_min_points', min_pts.get(),
        '--cluster_eps', eps.get(),
        '--fall_drop_ratio', fall_drop.get(),
        '--loiter_static_frames', loiter_frames.get(),
        '--chase_speed_threshold', chase_speed.get(),
        '--fight_speed_var_sum', fight_var.get(),
        '--point_size', point_size_var.get(),
        '--radar_inverted', 'true' if radar_inverted.get() else 'false',
        '--show_background', 'true' if show_background.get() else 'false',
        '--cluster_method', cluster_method.get(),
        '--enable_kalman', 'true' if enable_kalman.get() else 'false',
        '--viz_mode', str(viz_mode.get())
    ] + (['--work_dir', work_dir.get()] if work_dir.get() else []) + 
      (['--config', cfg_path.get()] if cfg_path.get() else []) + 
      (['--resume', 'true'] if resume.get() else []) + 
      (['--visualize', 'true'] if visualize.get() else []) + 
      (['--fps', fps.get()] if visualize.get() else []) + 
      (['--roi', roi.get()] if roi.get() else [])
    )).grid(row=8, column=0, pady=10)

    for i in range(4):
        tab.columnconfigure(i, weight=1)

    return tab

def main():
    root = tk.Tk()
    root.title('点云处理与可视化工具')
    nb = ttk.Notebook(root)
    nb.add(build_visual_tab(nb), text='可视化')
    nb.add(build_pipeline_tab(nb), text='处理管线')
    nb.pack(fill='both', expand=True)
    root.mainloop()

if __name__ == '__main__':
    main()
