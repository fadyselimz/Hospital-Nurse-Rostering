"""Hospital Nurse Rostering | Tkinter GUI for the existing three solvers.
Run from the repository root: python app.py
No changes to the algorithm modules or the shared objective are required.
"""
import csv
import json
import queue
import threading
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, font as tkfont
from matplotlib.text import Text
from matplotlib import font_manager
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from algorithms.backtracking import solve
from algorithms.genetic import run_ga
from algorithms.memetic import run_ma
from evaluator import evaluate, HARD_WEIGHT, W_REQUEST, W_NIGHTS, W_FAIR, W_OVER

ROOT = Path(__file__).resolve().parent
BG, WHITE, INK, MUTED, ACCENT, NAVY, LINE = '#fbf4f7', '#ffffff', '#352334', '#70596b', '#ad3566', '#46243f', '#ead9e2'
FONT = 'Segoe UI'
CHART_FONT = 'DejaVu Sans'
GREEN, RED, AMBER = '#13764b', '#b42335', '#a25b09'
ALGOS = ('Backtracking', 'Genetic (GA)', 'Memetic (MA)')
COLORS = ('#79516f', '#c34e7e', '#69529c')
SHIFTS = ('OFF', 'DAY', 'NIGHT', 'ONCALL')
SHIFT_SHORT = ('OFF', 'D', 'N', 'OC')
SHIFT_BG = ('#f0e9ed', '#f9d6e4', '#e5ddf7', '#fae8c8')
SHIFT_FG = ('#786674', '#8b2855', '#513781', '#855019')


# Central catalogue: presentation only; the existing evaluator remains authoritative.
RULES = {
    'H1': ('Missing staff', 'Penalise each missing nurse assignment below the daily demand for each shift.', HARD_WEIGHT),
    'H2': ('Night to Day transition', 'Penalise each Night shift followed by a Day shift on the next day.', HARD_WEIGHT),
    'H3': ('Maximum weekly shifts', 'Penalise each shift above the weekly limit in each seven-day block, starting from Day 1.', HARD_WEIGHT),
    'S1': ('Requested days off', 'Penalise each requested day off on which the nurse is assigned a working shift.', W_REQUEST),
    'S2': ('Consecutive Night shifts', 'Penalise each consecutive Night shift beyond the preferred limit.', W_NIGHTS),
    'S3': ('Workload fairness', 'Penalise the difference between the busiest and least busy nurse by total working shifts.', W_FAIR),
    'S4': ('Overstaffing', 'Penalise each nurse assignment above the daily demand for each shift.', W_OVER),
}

def constraint_breakdown(grid, inst):
    """Read-only diagnostics for the exact rules in evaluator.py; no new solver."""
    g = np.asarray(grid)
    demand = inst['demand']
    counts = np.array([(g == s).sum(axis=0) for s in (1, 2, 3)])
    need = np.array([demand[s] for s in SHIFTS[1:]])[:, None]
    h1 = int(np.maximum(need - counts, 0).sum())
    h2 = int(((g[:, :-1] == 2) & (g[:, 1:] == 1)).sum())
    h3 = sum(int(np.maximum((g[:, d:d+7] != 0).sum(axis=1) - inst['rules']['max_shifts_per_week'], 0).sum()) for d in range(0, g.shape[1], 7))
    s1 = sum(int(g[n['id'], d] != 0) for n in inst['nurses'] for d in n['requests_off'])
    streak = np.zeros(g.shape[0], dtype=int)
    s2 = 0
    for d in range(g.shape[1]):
        streak = (streak + 1) * (g[:, d] == 2)
        s2 += int((streak > inst['rules']['max_consecutive_nights']).sum())
    totals = (g != 0).sum(axis=1)
    s3 = int(totals.max() - totals.min())
    s4 = int(np.maximum(counts - need, 0).sum())
    return [(f'{key}  {RULES[key][0]}', count, RULES[key][2])
            for key, count in zip(('H1', 'H2', 'H3', 'S1', 'S2', 'S3', 'S4'), (h1, h2, h3, s1, s2, s3, s4))]


def normalize(name, grid, inst, elapsed, **extra):
    if grid is None:
        return dict(name=name, grid=None, hard=None, soft=None, cost=None, time=elapsed, **extra)
    hard, soft = evaluate(grid, inst)
    return dict(name=name, grid=grid, hard=hard, soft=soft, cost=HARD_WEIGHT*hard+soft,
                time=elapsed, **extra)


def execute(inst, params, events):
    """Sequential timings avoid competing solvers; all use the same instance."""
    base = dict(params['ga'])
    for i, name in enumerate(ALGOS):
        events.put(('start', i, name))
        started = time.perf_counter()
        try:
            if i == 0:
                grid, stats = solve(inst, time_limit=params['timeout'])
                result = normalize(name, grid, inst, time.perf_counter()-started,
                                   status=stats['status'], nodes=stats['nodes'], backtracks=stats['backtracks'])
            else:
                raw = run_ga(inst, **base) if i == 1 else run_ma(inst, **base, **params['ma'])
                result = normalize(name, raw['grid'], inst, time.perf_counter()-started,
                                   status='completed', evals=raw['evals'], history=raw['history'])
            events.put(('result', result))
        except Exception as exc:
            events.put(('result', dict(name=name, grid=None, status='error', error=str(exc),
                                       hard=None, soft=None, cost=None, time=time.perf_counter()-started)))
    events.put(('done',))


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title('RosterLab | Hospital Nurse Rostering')
        self.geometry('1320x850')
        self.minsize(1100, 700)
        self.configure(bg=BG)
        self.events = queue.Queue()
        self.results = {}
        self.snapshot = None
        self.nurses = []
        self.running = False
        self.fig_canvas = None
        self.fig = None
        global FONT, CHART_FONT
        families = set(tkfont.families(self))
        FONT = next((name for name in ('Inter', 'Segoe UI Variable Text', 'Segoe UI', 'Noto Sans', 'DejaVu Sans') if name in families), 'TkDefaultFont')
        chart_families = {f.name for f in font_manager.fontManager.ttflist}
        CHART_FONT = next((name for name in (FONT, 'Segoe UI', 'DejaVu Sans') if name in chart_families), 'DejaVu Sans')
        for name in ('TkDefaultFont', 'TkTextFont', 'TkMenuFont', 'TkHeadingFont'):
            tkfont.nametofont(name).configure(family=FONT, size=10, weight='bold' if name == 'TkHeadingFont' else 'normal')
        self._style()
        self._layout()
        self.load_preset('large_4week')
        self.protocol('WM_DELETE_WINDOW', self.close)

    def _style(self):
        s = ttk.Style(self); s.theme_use('clam')
        s.configure('.', font=(FONT, 10), background=BG, foreground=INK)
        s.configure('TFrame', background=BG)
        s.configure('Card.TFrame', background=WHITE)
        s.configure('TLabel', background=BG, foreground=INK)
        s.configure('Card.TLabel', background=WHITE, foreground=INK)
        s.configure('CardMuted.TLabel', background=WHITE, foreground=MUTED)
        s.configure('Rule.TLabel', background=WHITE, foreground=INK, font=(FONT, 11, 'bold'))
        s.configure('Muted.TLabel', background=BG, foreground=MUTED)
        s.configure('Title.TLabel', background=BG, foreground=INK, font=(FONT, 20, 'bold'))
        s.configure('Section.TLabel', background=WHITE, foreground=INK, font=(FONT, 13, 'bold'))
        s.configure('TButton', padding=(11, 7), background='#f4e5ec', foreground=INK, borderwidth=0, focuscolor=ACCENT)
        s.map('TButton', background=[('active', '#ead1de')])
        s.configure('Accent.TButton', background=ACCENT, foreground=WHITE, font=(FONT, 11, 'bold'), padding=(15, 10))
        s.map('Accent.TButton', background=[('disabled', '#caa3b7'), ('active', '#8e2852')], foreground=[('disabled', WHITE)])
        s.configure('TEntry', padding=4, fieldbackground=WHITE, bordercolor=LINE, lightcolor=LINE, darkcolor=LINE)
        s.configure('TCombobox', padding=4, fieldbackground=WHITE, background='#f4e5ec', bordercolor=LINE)
        s.map('TCombobox', fieldbackground=[('readonly', WHITE)], selectbackground=[('readonly', WHITE)], selectforeground=[('readonly', INK)])
        s.configure('TSpinbox', padding=4, fieldbackground=WHITE)
        s.configure('TNotebook', background=BG, borderwidth=0)
        s.configure('TNotebook.Tab', padding=(20, 9), background='#efdee7', foreground=MUTED, font=(FONT, 11, 'bold'))
        s.map('TNotebook.Tab', background=[('selected', WHITE), ('active', '#f4e5ec')], foreground=[('selected', ACCENT)], padding=[('selected', (20, 9)), ('!selected', (20, 9))])
        s.configure('TNotebook', bordercolor=LINE, lightcolor=LINE, darkcolor=LINE)
        s.configure('TSeparator', background=LINE)
        s.configure('Treeview', background=WHITE, fieldbackground=WHITE, foreground=INK, rowheight=31, borderwidth=0)
        s.configure('Treeview.Heading', background='#f5e9ef', foreground=INK, font=(FONT, 11, 'bold'), padding=7)
        s.map('Treeview', background=[('selected', '#f4d5e3')], foreground=[('selected', INK)])
        s.configure('Horizontal.TProgressbar', background=ACCENT, troughcolor='#f0e0e8', borderwidth=0)

    def _layout(self):
        head = tk.Frame(self, bg=NAVY, padx=24, pady=8); head.pack(fill='x')
        tk.Label(head, text='ROSTER / LAB', bg=NAVY, fg='#ffc4dc', font=(FONT, 12, 'bold')).pack(anchor='w')
        tk.Label(head, text='Hospital Nurse Rostering', bg=NAVY, fg=WHITE, font=(FONT, 21, 'bold')).pack(anchor='w')
        tk.Label(head, text='AI310 / CS361    •    Project 18    •    Three solvers, one shared objective', bg=NAVY, fg='#e9cbdc', font=(FONT, 10)).pack(anchor='w')
        footer = ttk.Frame(self, padding=(22, 9)); footer.pack(side='bottom', fill='x')
        self.status = tk.StringVar(value='Ready. Load a benchmark or create a custom roster.')
        ttk.Label(footer, textvariable=self.status, style='Muted.TLabel').pack(side='left')
        self.progress = ttk.Progressbar(footer, maximum=3, length=180); self.progress.pack(side='right')
        self.book = ttk.Notebook(self); self.book.pack(fill='both', expand=True, padx=20, pady=(12, 0))
        self.input_tab = ttk.Frame(self.book, padding=14); self.book.add(self.input_tab, text='01   Configure')
        self.rules_tab = ttk.Frame(self.book, padding=14); self.book.add(self.rules_tab, text='02   Scheduling rules')
        self.output_tab = ttk.Frame(self.book, padding=14); self.book.add(self.output_tab, text='03   Timetables')
        self.compare_tab = ttk.Frame(self.book, padding=14); self.book.add(self.compare_tab, text='04   Performance')
        self._inputs(); self._rules(); self._outputs(); self._comparison()

    def card(self, parent, title):
        f = ttk.Frame(parent, style='Card.TFrame', padding=13)
        ttk.Label(f, text=title, style='Section.TLabel').pack(anchor='w', pady=(0, 8))
        return f

    def field(self, parent, label, var, row, col, choices=None, width=11):
        ttk.Label(parent, text=label, style='Card.TLabel').grid(row=row, column=col, sticky='w', padx=(0, 8), pady=2)
        if choices:
            w = ttk.Combobox(parent, textvariable=var, values=choices, state='readonly', width=width)
        else:
            w = ttk.Entry(parent, textvariable=var, width=width)
        w.grid(row=row, column=col+1, sticky='ew', padx=(0, 12), pady=2)
        return w

    def _inputs(self):
        top = ttk.Frame(self.input_tab); top.pack(fill='x', pady=(0, 12))
        ttk.Label(top, text='Build your scheduling scenario', style='Title.TLabel').pack(side='left')
        self.run_btn = ttk.Button(top, text='Run all 3 algorithms  →', style='Accent.TButton', command=self.run); self.run_btn.pack(side='right')
        viewport=ttk.Frame(self.input_tab);viewport.pack(fill='both',expand=True)
        cv=tk.Canvas(viewport,bg=BG,highlightthickness=0);sb=ttk.Scrollbar(viewport,orient='vertical',command=cv.yview)
        cv.configure(yscrollcommand=sb.set);sb.pack(side='right',fill='y');cv.pack(side='left',fill='both',expand=True)
        layout=ttk.Frame(cv);win=cv.create_window((0,0),window=layout,anchor='nw')
        layout.bind('<Configure>',lambda e:cv.configure(scrollregion=cv.bbox('all')))
        cv.bind('<Configure>',lambda e:cv.itemconfigure(win,width=e.width,height=max(e.height,layout.winfo_reqheight())))
        layout.columnconfigure(0, weight=1); layout.columnconfigure(1, weight=1); layout.rowconfigure(0, weight=1)
        left = ttk.Frame(layout); left.grid(row=0,column=0,sticky='nsew',padx=(0,7))
        right = ttk.Frame(layout); right.grid(row=0,column=1,sticky='nsew',padx=(7,0))
        self.v = {k:tk.StringVar(value=str(v)) for k,v in dict(n=20, days=28, day=4, night=3, oncall=1, week=5, nights=2,
                   pop=40, gens=150, seed=42, pc=0.9, pm=0.01, k=3, elite=2, selection='tournament', crossover='nurse_rows',
                   mutation='mixed', survivor='generational', ls_iters=100, ls_rate=0.2, fill_k=4, timeout=10).items()}
        f=self.card(left,'Scenario & staffing'); f.pack(fill='x',pady=(0,9))
        b=ttk.Frame(f,style='Card.TFrame'); b.pack(fill='x',pady=(0,5))
        self.preset=tk.StringVar(value='large_4week')
        ttk.Combobox(b,textvariable=self.preset,values=('small_1week','medium_2week','large_4week'),state='readonly',width=17).pack(side='left')
        ttk.Button(b,text='Load',command=lambda:self.load_preset(self.preset.get())).pack(side='left',padx=5)
        ttk.Button(b,text='Import JSON',command=self.import_json).pack(side='left',padx=3)
        ttk.Button(b,text='Save JSON',command=self.save_json).pack(side='left',padx=3)
        g=ttk.Frame(f,style='Card.TFrame');g.pack(fill='x')
        for row, col, label, key in [(0,0,'Nurses','n'),(0,2,'Days','days'),(1,0,'Day demand','day'),(1,2,'Night demand','night'),(2,0,'On-call demand','oncall')]:
            self.field(g,label,self.v[key],row,col)
        ttk.Button(g,text='Apply size',command=self.resize_nurses).grid(row=2,column=2,columnspan=2,sticky='ew',padx=(0,12),pady=3)
        ttk.Label(f,text='Set daily minimum staffing levels for each shift.',style='CardMuted.TLabel').pack(anchor='w',pady=(5,0))
        f=self.card(left,'Nurse profiles & preferences');f.pack(fill='both',expand=True)
        ttk.Label(f,text='Select a row to edit. Days off use 1-based day numbers.',style='Card.TLabel').pack(anchor='w')
        box=ttk.Frame(f,style='Card.TFrame')
        self.nurse_tree=ttk.Treeview(box,columns=('name','level','off'),show='headings',height=4,selectmode='browse')
        for c,t,w in [('name','Nurse name',135),('level','Level',90),('off','Requested days off',180)]:
            self.nurse_tree.heading(c,text=t);self.nurse_tree.column(c,width=w,anchor='w')
        sb=ttk.Scrollbar(box,orient='vertical',command=self.nurse_tree.yview);self.nurse_tree.configure(yscrollcommand=sb.set)
        self.nurse_tree.pack(side='left',fill='both',expand=True);sb.pack(side='right',fill='y')
        self.nurse_tree.bind('<<TreeviewSelect>>',self.select_nurse)
        self.edit_name=tk.StringVar();self.edit_level=tk.StringVar(value='junior');self.edit_off=tk.StringVar()
        g=ttk.Frame(f,style='Card.TFrame');g.pack(fill='x')
        self.field(g,'Name',self.edit_name,0,0,width=14);self.field(g,'Level',self.edit_level,0,2,('senior','junior'),width=9)
        self.field(g,'Days off',self.edit_off,1,0,width=14)
        ttk.Button(g,text='Save nurse',command=self.save_nurse).grid(row=1,column=2,columnspan=2,sticky='ew',padx=(0,12))
        box.pack(fill='both',expand=True,pady=6)
        f=self.card(right,'Shared evolutionary settings');f.pack(fill='x',pady=(0,9))
        ttk.Label(f,text='GA and MA use identical settings here; only MA adds local search.',style='Card.TLabel',wraplength=520).pack(anchor='w')
        g=ttk.Frame(f,style='Card.TFrame');g.pack(fill='x',pady=4)
        for row,col,label,key,choices in [(0,0,'Population','pop',None),(0,2,'Generations','gens',None),(1,0,'Seed','seed',None),(1,2,'Elite count','elite',None),(2,0,'Crossover p','pc',None),(2,2,'Mutation p','pm',None),(3,0,'Selection','selection',('tournament','roulette','rank')),(3,2,'Tournament k','k',None),(4,0,'Crossover','crossover',('nurse_rows','uniform_cell','day_cut')),(4,2,'Mutation','mutation',('mixed','cell','swap_days','swap_nurses')),(5,0,'Survivors','survivor',('generational','mu_plus_lambda'))]:
            self.field(g,label,self.v[key],row,col,choices,width=14 if choices else 9)
        ttk.Button(f,text='Quick demo defaults',command=lambda:self.set_params(40,150)).pack(anchor='w')
        f=self.card(right,'Solver-specific controls');f.pack(fill='x',pady=(0,9))
        g=ttk.Frame(f,style='Card.TFrame');g.pack(fill='x')
        for row,col,label,key in [(0,0,'BT time limit (s)','timeout'),(0,2,'MA LS steps','ls_iters'),(1,0,'MA LS rate','ls_rate'),(1,2,'MA fill k','fill_k')]:self.field(g,label,self.v[key],row,col)
        ttk.Button(right,text='Review scheduling rules  →',command=lambda:self.book.select(self.rules_tab)).pack(anchor='w')

    def _rules(self):
        top=ttk.Frame(self.rules_tab);top.pack(fill='x',pady=(0,12))
        ttk.Label(top,text='Scheduling rules',style='Title.TLabel').pack(anchor='w')
        ttk.Label(top,text='One constraint model shared by all three solvers.',style='Muted.TLabel').pack(anchor='w',pady=(4,0))
        controls=self.card(self.rules_tab,'Adjustable limits');controls.pack(fill='x',pady=(0,12))
        fields=ttk.Frame(controls,style='Card.TFrame');fields.pack(fill='x')
        self.field(fields,'Maximum shifts per week',self.v['week'],0,0,width=8)
        self.field(fields,'Preferred consecutive nights',self.v['nights'],0,2,width=8)
        # Scrollable catalogue keeps rules readable on smaller screens.
        viewport=ttk.Frame(self.rules_tab);viewport.pack(fill='both',expand=True)
        cv=tk.Canvas(viewport,bg=BG,highlightthickness=0)
        sb=ttk.Scrollbar(viewport,orient='vertical',command=cv.yview);cv.configure(yscrollcommand=sb.set)
        sb.pack(side='right',fill='y');cv.pack(side='left',fill='both',expand=True)
        layout=ttk.Frame(cv);win=cv.create_window((0,0),window=layout,anchor='nw')
        layout.bind('<Configure>',lambda e:cv.configure(scrollregion=cv.bbox('all')))
        cv.bind('<Configure>',lambda e:cv.itemconfigure(win,width=e.width))
        layout.columnconfigure(0,weight=1,uniform='rules');layout.columnconfigure(1,weight=1,uniform='rules')
        descriptions=[('Hard constraints','Required for a feasible roster.',('H1','H2','H3')),('Soft constraints','Preferences used to optimise roster quality.',('S1','S2','S3','S4'))]
        for col,(title,caption,keys) in enumerate(descriptions):
            card=self.card(layout,title);card.grid(row=0,column=col,sticky='nsew',padx=(0,7) if col==0 else (7,0))
            ttk.Label(card,text=caption,style='CardMuted.TLabel').pack(anchor='w',pady=(0,10))
            for key in keys:
                name,desc,weight=RULES[key]
                row=ttk.Frame(card,style='Card.TFrame');row.pack(fill='x',pady=(5,8))
                badge=tk.Label(row,text=key,bg='#f6dce7' if col==0 else '#eee5f6',fg=ACCENT if col==0 else '#69529c',font=(FONT,10,'bold'),padx=8,pady=4)
                badge.pack(side='left',anchor='n',padx=(0,10))
                body=ttk.Frame(row,style='Card.TFrame');body.pack(side='left',fill='x',expand=True)
                title_row=ttk.Frame(body,style='Card.TFrame');title_row.pack(fill='x')
                ttk.Label(title_row,text=name,style='Rule.TLabel').pack(side='left',anchor='w')
                ttk.Label(title_row,text=f'Weight: {weight:,}',style='CardMuted.TLabel').pack(side='right',anchor='e',padx=(6,0))
                explanation=ttk.Label(body,text=desc,style='Card.TLabel',wraplength=385,justify='left');explanation.pack(anchor='w',fill='x',pady=(1,1))
                body.bind('<Configure>',lambda e,w=explanation:w.configure(wraplength=max(150,e.width-6)))
                if key!=keys[-1]:ttk.Separator(card).pack(fill='x',pady=(0,3))
        foot=ttk.Frame(layout,style='Card.TFrame',padding=10);foot.grid(row=1,column=0,columnspan=2,sticky='ew',pady=(8,0))
        ttk.Label(foot,text=f'Objective  /  Cost = {HARD_WEIGHT:,} × hard violations + soft penalty',style='Rule.TLabel').pack(anchor='w')

    def set_params(self,p,g):
        self.v['pop'].set(p);self.v['gens'].set(g)
        for k,x in dict(seed=42,pc=.9,pm=.01,k=3,elite=2,selection='tournament',crossover='nurse_rows',mutation='mixed',survivor='generational',ls_iters=100,ls_rate=.2,fill_k=4,timeout=10).items():self.v[k].set(x)

    def _outputs(self):
        self.out_title=ttk.Label(self.output_tab,text='Timetables from your next run',style='Title.TLabel');self.out_title.pack(anchor='w',pady=(0,8))
        self.out_note=ttk.Label(self.output_tab,text='Each solver gets its own schedule and validity diagnostics.',style='Muted.TLabel');self.out_note.pack(anchor='w',pady=(0,8))
        self.sched_book=ttk.Notebook(self.output_tab);self.sched_book.pack(fill='both',expand=True)
        self.sched_frames={}
        for name in ALGOS:
            f=ttk.Frame(self.sched_book,padding=10);self.sched_book.add(f,text=name);self.sched_frames[name]=f
            ttk.Label(f,text='No result yet. Configure and run all algorithms.').pack(pady=30)

    def _comparison(self):
        self.comp_title=ttk.Label(self.compare_tab,text='Algorithm performance',style='Title.TLabel');self.comp_title.pack(anchor='w')
        self.comp_context=ttk.Label(self.compare_tab,text='',style='Muted.TLabel');self.comp_context.pack(anchor='w')
        self.winner=ttk.Label(self.compare_tab,text='Run the algorithms to compare measured results.',style='Muted.TLabel');self.winner.pack(anchor='w',pady=(3,8))
        box=ttk.Frame(self.compare_tab);box.pack(fill='x')
        columns=('algo','status','cost','hard','soft','time','evals','nodes','backs')
        self.comp_tree=ttk.Treeview(box,columns=columns,show='headings',height=3)
        for c,t,w in zip(columns,('Algorithm','Status','Total cost','Hard','Soft','Time (s)','Fitness evals','Nodes','Backtracks'),(145,125,95,65,65,90,105,85,90)):
            self.comp_tree.heading(c,text=t);self.comp_tree.column(c,width=w,anchor='w' if c in ('algo','status') else 'center')
        self.comp_tree.pack(fill='x')
        self.comp_tree.tag_configure('bad',foreground=RED);self.comp_tree.tag_configure('ok',foreground=GREEN)
        row=ttk.Frame(self.compare_tab);row.pack(fill='x',pady=6)
        ttk.Label(row,text='Same generations ≠ same evaluation budget. BT nodes are not fitness evaluations.',style='Muted.TLabel').pack(side='left')
        ttk.Button(row,text='Export metrics CSV',command=self.export_metrics).pack(side='right')
        self.chart_tabs=ttk.Notebook(self.compare_tab);self.chart_tabs.pack(fill='both',expand=True)
        self.chart_frames={}
        for key,label in [('overview','Cost & runtime'),('ga','GA generations'),('ma','MA generations'),('convergence','GA vs MA')]:
            f=ttk.Frame(self.chart_tabs,style='Card.TFrame');self.chart_tabs.add(f,text=label);self.chart_frames[key]=f
            ttk.Label(f,text='Charts will appear after a run.',style='Card.TLabel').pack(pady=30)
        self.chart_canvases=[]

    def _integer(self,key,low,high):
        try:x=int(self.v[key].get())
        except ValueError:raise ValueError(f'{key}: enter a whole number.')
        if not low<=x<=high:raise ValueError(f'{key}: must be between {low} and {high}.')
        return x

    def _number(self,key,low,high):
        try:x=float(self.v[key].get())
        except ValueError:raise ValueError(f'{key}: enter a number.')
        if not low<=x<=high:raise ValueError(f'{key}: must be between {low} and {high}.')
        return x

    def refresh_nurses(self):
        self.nurse_tree.delete(*self.nurse_tree.get_children())
        for n in self.nurses:self.nurse_tree.insert('', 'end',iid=str(n['id']),values=(n['name'],n['level'],', '.join(str(d+1) for d in n['requests_off']) or '—'))
        self.edit_name.set('');self.edit_off.set('');self.edit_level.set('junior')
        if self.nurses:self.nurse_tree.selection_set('0');self.select_nurse()

    def select_nurse(self,event=None):
        sel=self.nurse_tree.selection()
        if not sel:return
        n=self.nurses[int(sel[0])];self.edit_name.set(n['name']);self.edit_level.set(n['level']);self.edit_off.set(', '.join(str(d+1) for d in n['requests_off']))

    def save_nurse(self):
        try:
            sel=self.nurse_tree.selection()
            if not sel:raise ValueError('Select a nurse first.')
            i=int(sel[0]);days=self._integer('days',1,28);name=self.edit_name.get().strip()
            if not name:raise ValueError('Nurse name cannot be blank.')
            off=sorted(set(int(x.strip())-1 for x in self.edit_off.get().split(',') if x.strip()))
            if any(not 0<=d<days for d in off):raise ValueError(f'Days off must be between 1 and {days}.')
            self.nurses[i].update(name=name,level=self.edit_level.get(),requests_off=off)
            self.nurse_tree.item(str(i),values=(name,self.edit_level.get(),', '.join(str(d+1) for d in off) or '—'))
            self.status.set(f'Saved profile: {name}')
        except ValueError as e:messagebox.showerror('Invalid nurse profile',str(e),parent=self)

    def resize_nurses(self):
        try:
            n=self._integer('n',1,30);days=self._integer('days',1,28)
            new=[dict(id=i,name=f'Nurse_{i+1}',level='senior' if i%3==0 else 'junior',requests_off=[]) for i in range(n)]
            for i in range(min(n,len(self.nurses))):new[i]=dict(self.nurses[i],requests_off=[d for d in self.nurses[i]['requests_off'] if d<days])
            self.nurses=new;self.refresh_nurses();self.status.set(f'Applied {n} nurses × {days} days. Out-of-range days-off requests removed.')
        except ValueError as e:messagebox.showerror('Invalid size',str(e),parent=self)

    def load_preset(self,name):
        try:self.load_file(ROOT/'data'/f'{name}.json')
        except Exception as e:messagebox.showerror('Cannot load preset',str(e),parent=self)

    def load_file(self,path):
        with open(path,encoding='utf-8') as f:inst=json.load(f)
        n,d=inst['num_nurses'],inst['num_days'];r=inst['rules'];dem=inst['demand'];ns=inst['nurses']
        if not isinstance(n,int) or not isinstance(d,int) or not 1<=n<=30 or not 1<=d<=28 or len(ns)!=n:raise ValueError('Supported size: 1–30 nurses, 1–28 days, with one profile per nurse.')
        if r.get('no_day_after_night') is not True:raise ValueError('This engine always enforces no DAY after NIGHT; imported rule must be true.')
        if inst.get('shift_codes',dict(zip(SHIFTS,range(4))))!=dict(zip(SHIFTS,range(4))):raise ValueError('Shift codes must be OFF=0, DAY=1, NIGHT=2, ONCALL=3.')
        if set(dem)!=set(SHIFTS[1:]):raise ValueError('Demand must contain DAY, NIGHT and ONCALL only.')
        if not all(type(x) is int and 0<=x<=n for x in dem.values()) or not 1<=r['max_shifts_per_week']<=7 or not 1<=r['max_consecutive_nights']<=28:raise ValueError('Invalid demand or rule values.')
        for i,p in enumerate(ns):
            if p['id']!=i or p['level'] not in ('senior','junior') or not isinstance(p['name'],str) or not p['name'].strip() or any(type(x) is not int or not 0<=x<d for x in p['requests_off']):raise ValueError('Nurse IDs must be ordered 0..N-1 with valid name, level and zero-based requests_off.')
        for k,x in dict(n=n,days=d,day=dem['DAY'],night=dem['NIGHT'],oncall=dem['ONCALL'],week=r['max_shifts_per_week'],nights=r['max_consecutive_nights']).items():self.v[k].set(x)
        self.nurses=ns;self.refresh_nurses();self.status.set(f'Loaded {Path(path).name}.')

    def import_json(self):
        p=filedialog.askopenfilename(filetypes=[('JSON instance','*.json')],parent=self)
        if p:
            try:self.load_file(p)
            except Exception as e:messagebox.showerror('Invalid instance',str(e),parent=self)

    def instance(self):
        n=self._integer('n',1,30);d=self._integer('days',1,28)
        if len(self.nurses)!=n:raise ValueError('Click Apply size to update nurse profiles first.')
        ns=json.loads(json.dumps(self.nurses))
        for nurse in ns:
            if any(not 0<=i<d for i in nurse['requests_off']):raise ValueError('Click Apply size or update out-of-range day-off requests.')
        demand={s:self._integer(k,0,n) for s,k in zip(SHIFTS[1:],('day','night','oncall'))}
        return dict(name='gui_instance',num_nurses=n,num_days=d,shift_codes=dict(zip(SHIFTS,range(4))),demand=demand,
                    rules=dict(max_shifts_per_week=self._integer('week',1,7),max_consecutive_nights=self._integer('nights',1,28),no_day_after_night=True),nurses=ns)

    def params(self,inst):
        p=self._integer('pop',2,300);elite=self._integer('elite',0,p-1)
        if inst['num_days']==1 and self.v['crossover'].get()=='day_cut':raise ValueError('Day-cut crossover requires at least 2 days.')
        return dict(timeout=self._number('timeout',.1,120),ga=dict(pop_size=p,generations=self._integer('gens',1,1000),
                    seed=self._integer('seed',0,2**32-1),elite=elite,pc=self._number('pc',0,1),pm=self._number('pm',0,1),
                    tournament_k=self._integer('k',1,300),selection=self.v['selection'].get(),crossover_op=self.v['crossover'].get(),
                    mutation_op=self.v['mutation'].get(),survivor=self.v['survivor'].get()),
                    ma=dict(ls_iters=self._integer('ls_iters',0,500),ls_rate=self._number('ls_rate',0,1),fill_k=self._integer('fill_k',1,30)))

    def save_json(self):
        try:inst=self.instance()
        except ValueError as e:messagebox.showerror('Invalid scenario',str(e),parent=self);return
        p=filedialog.asksaveasfilename(defaultextension='.json',filetypes=[('JSON','*.json')],parent=self)
        if p:
            try:Path(p).write_text(json.dumps(inst,indent=2),encoding='utf-8')
            except OSError as e:messagebox.showerror('Export failed',str(e),parent=self)

    def run(self):
        if self.running:return
        try:inst=self.instance();params=self.params(inst)
        except ValueError as e:messagebox.showerror('Check inputs',str(e),parent=self);return
        n,d=inst['num_nurses'],inst['num_days'];daily=sum(inst['demand'].values());weekly=inst['rules']['max_shifts_per_week']
        impossible=daily>n or any(min(7,d-i)*daily>n*min(weekly,min(7,d-i)) for i in range(0,d,7))
        if impossible and not messagebox.askyesno('Capacity warning','Demand exceeds available capacity. A feasible schedule is impossible under these limits. Run anyway to inspect solver behavior?',parent=self):return
        if params['ga']['pop_size']*params['ga']['generations']*(1+params['ma']['ls_rate']*params['ma']['ls_iters'])>500000 and not messagebox.askyesno('Large search budget','This configuration may take a long time. Run all three solvers anyway?',parent=self):return
        if daily*d>800:
            messagebox.showerror('Scenario too large','Backtracking uses recursive calls. This GUI limits required slots to 800 to avoid Python recursion overflow.',parent=self);return
        self.running=True;self.run_btn.state(['disabled']);self.progress['value']=0
        self.results={};self.snapshot=inst;self.run_params=params
        ga=params['ga'];ma=params['ma'];self.comp_context.config(text=f'{n} nurses × {d} days  |  P={ga["pop_size"]}  G={ga["generations"]}  Seed={ga["seed"]}  |  MA: LS={ma["ls_iters"]}, rate={ma["ls_rate"]}  |  BT limit={params["timeout"]:g}s')
        for f in self.sched_frames.values():
            for w in f.winfo_children():w.destroy()
            ttk.Label(f,text='Waiting for solver…').pack(pady=30)
        self.comp_tree.delete(*self.comp_tree.get_children());self.winner.config(text='Solvers are running…')
        for f in self.chart_frames.values():
            for w in f.winfo_children():w.destroy()
            ttk.Label(f,text='Waiting for results…',style='Card.TLabel').pack(pady=30)
        self.chart_canvases.clear()
        self.out_title.config(text=f'Timetables  /  {n} nurses × {d} days')
        self.out_note.config(text=f'Demand D/N/OC: {inst["demand"]["DAY"]}/{inst["demand"]["NIGHT"]}/{inst["demand"]["ONCALL"]} per day  •  Week max {weekly}  •  Snapshot of submitted inputs')
        self.book.select(self.output_tab);self.sched_book.select(0)
        threading.Thread(target=execute,args=(inst,params,self.events),daemon=True).start();self.after(80,self.poll)

    def poll(self):
        while True:
            try:event=self.events.get_nowait()
            except queue.Empty:break
            if event[0]=='start':self.status.set(f'Running {event[2]} ({event[1]+1}/3)…')
            elif event[0]=='result':
                r=event[1];self.results[r['name']]=r;self.progress['value']=len(self.results);self.render_schedule(r);self.update_comparison()
            elif event[0]=='done':
                self.running=False;self.run_btn.state(['!disabled']);self.status.set('All three solvers finished. Review timetables and performance.');self.render_charts();return
        if self.running:self.after(80,self.poll)

    @staticmethod
    def status_text(r):
        if r['grid'] is None:return dict(timeout='Timed out',infeasible='Infeasible',error='Error').get(r['status'],r['status'])
        return 'Feasible' if r['hard']==0 else 'Hard violations'

    def render_schedule(self,r):
        f=self.sched_frames[r['name']]
        for w in f.winfo_children():w.destroy()
        line=ttk.Frame(f);line.pack(fill='x',pady=(0,8))
        color=GREEN if r['hard']==0 else (RED if r['grid'] is not None else AMBER)
        tk.Label(line,text=self.status_text(r).upper(),bg=color,fg=WHITE,padx=10,pady=5,font=(FONT,10,'bold')).pack(side='left')
        if r['grid'] is None:
            ttk.Label(f,text=r.get('error','No complete roster returned by this solver. A timeout does not prove infeasibility.'),wraplength=850).pack(anchor='w',pady=20);return
        for text in [f'Cost  {r["cost"]:,}',f'Hard  {r["hard"]}',f'Soft  {r["soft"]}',f'Time  {r["time"]:.4f}s']:
            ttk.Label(line,text=text,font=(FONT,11,'bold')).pack(side='left',padx=12)
        ttk.Button(line,text='Export roster CSV',command=lambda:self.export_roster(r)).pack(side='right')
        legend=ttk.Frame(f);legend.pack(fill='x',pady=(0,6))
        for i,s in enumerate(SHIFTS):tk.Label(legend,text=s,bg=SHIFT_BG[i],fg=SHIFT_FG[i],padx=11,pady=3,font=(FONT,9,'bold')).pack(side='left',padx=(0,6))
        ttk.Label(legend,text='* = worked on requested day off   •   Red coverage cell = shortage',style='Muted.TLabel').pack(side='left',padx=5)
        split=ttk.Panedwindow(f,orient='vertical');split.pack(fill='both',expand=True)
        table=ttk.Frame(split,style='Card.TFrame');split.add(table,weight=3)
        canvas=tk.Canvas(table,bg=WHITE,highlightthickness=0);h=ttk.Scrollbar(table,orient='horizontal',command=canvas.xview);v=ttk.Scrollbar(table,orient='vertical',command=canvas.yview)
        canvas.configure(xscrollcommand=h.set,yscrollcommand=v.set);canvas.grid(row=0,column=0,sticky='nsew');v.grid(row=0,column=1,sticky='ns');h.grid(row=1,column=0,sticky='ew');table.rowconfigure(0,weight=1);table.columnconfigure(0,weight=1)
        g=r['grid'];inst=self.snapshot;n,d=g.shape;cw=max(43,min(150,(self.winfo_width()-340)//d));rh=29;label=165;totalw=65
        def rect(x,y,w,h,bg,text,fg=INK,bold=False):
            canvas.create_rectangle(x,y,x+w,y+h,fill=bg,outline=WHITE,width=1)
            canvas.create_text(x+w/2,y+h/2,text=text,fill=fg,font=(FONT,9,'bold' if bold else 'normal'))
        rect(0,0,label,rh,NAVY,'NURSE / LEVEL',WHITE,True)
        for j in range(d):rect(label+j*cw,0,cw,rh,NAVY,str(j+1),WHITE,True)
        rect(label+d*cw,0,totalw,rh,NAVY,'TOTAL',WHITE,True)
        for i,nurse in enumerate(inst['nurses']):
            y=(i+1)*rh;txt=f'{nurse["name"][:16]}  ·  {nurse["level"][:1].upper()}'
            rect(0,y,label,rh,'#f5e9ef',txt,INK,True)
            for j in range(d):
                code=int(g[i,j]);star='*' if code!=0 and j in nurse['requests_off'] else ''
                rect(label+j*cw,y,cw,rh,SHIFT_BG[code],SHIFT_SHORT[code]+star,SHIFT_FG[code],True)
                if j and j%7==0:canvas.create_line(label+j*cw,y,label+j*cw,y+rh,fill='#c3a5b8',width=2)
            rect(label+d*cw,y,totalw,rh,'#f5e9ef',str(int((g[i]!=0).sum())))
        for i,s in enumerate(SHIFTS[1:],1):
            y=(n+i)*rh;need=inst['demand'][s];rect(0,y,label,rh,'#efdee7',f'{s} / required {need}',INK,True)
            for j in range(d):
                count=int((g[:,j]==i).sum());rect(label+j*cw,y,cw,rh,'#fbdde1' if count<need else '#e5f2eb',str(count),RED if count<need else GREEN,True)
            rect(label+d*cw,y,totalw,rh,'#f5e9ef',str(int((g==i).sum())))
        canvas.configure(scrollregion=(0,0,label+d*cw+totalw,(n+4)*rh))
        diag=ttk.Frame(split);split.add(diag,weight=2)
        ttk.Label(diag,text='Constraint diagnostics  /  actual violations and penalty',font=(FONT,11,'bold')).pack(anchor='w',pady=(6,4))
        tr=ttk.Treeview(diag,columns=('rule','type','count','weight','penalty'),show='headings',height=6)
        for c,t,w in [('rule','Constraint',330),('type','Category',95),('count','Count / gap',90),('weight','Weight',90),('penalty','Penalty',100)]:tr.heading(c,text=t);tr.column(c,width=w,anchor='w' if c=='rule' else 'center')
        tr.tag_configure('hard_bad',foreground=RED,background='#fce6eb')
        tr.tag_configure('soft_bad',foreground='#855019',background='#fff6e6')
        tr.tag_configure('clear',foreground=INK)
        for rule,count,weight in constraint_breakdown(g,inst):
            hard=rule.startswith('H');tag=('hard_bad' if hard else 'soft_bad') if count else 'clear'
            tr.insert('','end',values=(rule,'Hard' if hard else 'Soft',count,weight,count*weight),tags=(tag,))
        ds=ttk.Scrollbar(diag,orient='vertical',command=tr.yview);tr.configure(yscrollcommand=ds.set);ds.pack(side='right',fill='y');tr.pack(side='left',fill='both',expand=True)

    def update_comparison(self):
        self.comp_tree.delete(*self.comp_tree.get_children())
        for name in ALGOS:
            if name not in self.results:continue
            r=self.results[name];fmt=lambda x:'—' if x is None else f'{x:,}'
            self.comp_tree.insert('','end',values=(name,self.status_text(r),fmt(r['cost']),fmt(r['hard']),fmt(r['soft']),f'{r["time"]:.4f}',fmt(r.get('evals')),fmt(r.get('nodes')),fmt(r.get('backtracks'))),tags=('ok' if r['hard']==0 else 'bad',))
        feasible=[r for r in self.results.values() if r['hard']==0]
        if feasible:
            best=min(r['soft'] for r in feasible);names=' / '.join(r['name'] for r in feasible if r['soft']==best)
            fastest=min(feasible,key=lambda r:r['time'])['name']
            self.winner.config(text=f'Best feasible quality: {names} (soft {best})  •  Fastest feasible: {fastest}  •  Single-run results')
        else:self.winner.config(text='No feasible roster returned so far. Infeasible candidates are not valid timetables.')

    def draw_chart(self,key,fig):
        fig.subplots_adjust(left=.09,right=.95,bottom=.22,top=.85,wspace=.30)
        for ax in fig.axes:
            ax.set_facecolor(WHITE)
            for spine in ax.spines.values(): spine.set_color(LINE)
            ax.tick_params(colors=MUTED)
            ax.title.set_color(INK);ax.title.set_fontweight('bold')
            ax.xaxis.label.set_color(MUTED);ax.yaxis.label.set_color(MUTED)
            legend=ax.get_legend()
            if legend:legend.get_frame().set_edgecolor(LINE)
        for artist in fig.findobj(Text): artist.set_fontfamily(CHART_FONT)
        f=self.chart_frames[key]
        for w in f.winfo_children():w.destroy()
        fc=FigureCanvasTkAgg(fig,master=f);fc.draw();fc.get_tk_widget().pack(fill='both',expand=True);self.chart_canvases.append(fc);self.after_idle(fc.draw_idle)

    def render_charts(self):
        scored=[self.results[n] for n in ALGOS if n in self.results and self.results[n]['cost'] is not None]
        fig=Figure(figsize=(9,2.7),dpi=100,facecolor=WHITE);a,b=fig.subplots(1,2)
        if scored:
            labels=[r['name'] for r in scored];values=[r['cost'] for r in scored];colors=[COLORS[ALGOS.index(x)] for x in labels]
            bars=a.bar(labels,np.log10(np.array(values)+1),color=colors);a.bar_label(bars,labels=[f'{x:,}' for x in values],padding=3,fontsize=9);a.set_ylim(0,max(1,max(np.log10(np.array(values)+1))*1.18))
        a.set_title('Total cost (lower is better)');a.set_ylabel('log10(cost + 1)')
        allr=list(self.results.values());bars=b.bar([r['name'] for r in allr],[r['time'] for r in allr],color=[COLORS[ALGOS.index(r['name'])] for r in allr]);b.bar_label(bars,labels=[f'{r["time"]:.3f}s' for r in allr],padding=3,fontsize=9);b.set_ylim(0,max(.01,max(r['time'] for r in allr)*1.22));b.set_title('Measured wall time (includes failures)');b.set_ylabel('Seconds')
        for ax in (a,b):ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);ax.tick_params(axis='x',labelsize=9)
        self.draw_chart('overview',fig)
        for key,name in [('ga',ALGOS[1]),('ma',ALGOS[2])]:
            fig=Figure(figsize=(9,2.7),dpi=100,facecolor=WHITE);ax=fig.add_subplot(111);hist=self.results.get(name,{}).get('history')
            if hist:
                ax.plot(np.log10(np.array(hist['best'])+1),color=COLORS[ALGOS.index(name)],linewidth=2,label='Best in generation');ax.plot(np.log10(np.array(hist['mean'])+1),color='#967f8f',linestyle='--',label='Population mean');ax.legend()
            else:ax.text(.5,.5,'No history available',transform=ax.transAxes,ha='center')
            ax.set(title=f'{name} / performance across generations',xlabel='Generation (0 = initial population)',ylabel='log10(cost + 1)');ax.grid(alpha=.2);self.draw_chart(key,fig)
        fig=Figure(figsize=(9,2.7),dpi=100,facecolor=WHITE);axes=fig.subplots(1,2)
        for name in ALGOS[1:]:
            hist=self.results.get(name,{}).get('history')
            if hist:
                y=np.log10(np.array(hist['best'])+1);color=COLORS[ALGOS.index(name)];axes[0].plot(y,label=name,color=color,linewidth=2);axes[1].plot(hist['evals'],y,label=name,color=color,linewidth=2)
        for ax,title,x in zip(axes,('By generation','By actual evaluation count'),('Generation','Fitness evaluations')):
            ax.set(title=title,xlabel=x,ylabel='log10(best cost + 1)');ax.grid(alpha=.2)
            if ax.lines:ax.legend()
        self.draw_chart('convergence',fig)

    def export_roster(self,r):
        if r['grid'] is None:return
        p=filedialog.asksaveasfilename(defaultextension='.csv',filetypes=[('CSV','*.csv')],parent=self)
        if p:
            try:
                with open(p,'w',newline='',encoding='utf-8-sig') as f:
                    w=csv.writer(f);w.writerow(['Nurse','Level']+[f'Day {i+1}' for i in range(r['grid'].shape[1])]+['Total shifts'])
                    for n,row in zip(self.snapshot['nurses'],r['grid']):w.writerow([n['name'],n['level']]+[SHIFTS[int(s)] for s in row]+[int((row!=0).sum())])
                self.status.set('Roster exported. Check validity in the performance table.')
            except OSError as e:messagebox.showerror('Export failed',str(e),parent=self)

    def export_metrics(self):
        if not self.results:messagebox.showinfo('No results','Run the solvers first.',parent=self);return
        p=filedialog.asksaveasfilename(defaultextension='.csv',filetypes=[('CSV','*.csv')],parent=self)
        if p:
            try:
                with open(p,'w',newline='',encoding='utf-8-sig') as f:
                    keys=['name','status','cost','hard','soft','time','evals','nodes','backtracks'];w=csv.writer(f);w.writerow(keys)
                    for r in self.results.values():w.writerow([self.status_text(r) if k=='status' else r.get(k,'') for k in keys])
                self.status.set('Metrics exported.')
            except OSError as e:messagebox.showerror('Export failed',str(e),parent=self)

    def close(self):
        if self.running and not messagebox.askyesno('Exit','Solvers are still running. Close the application?',parent=self):return
        self.destroy()


if __name__=='__main__':
    App().mainloop()
