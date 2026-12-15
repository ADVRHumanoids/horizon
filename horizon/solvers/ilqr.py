try:
    from horizon.solvers import pyilqr
    from horizon.solvers.pyilqr import IterativeLQR
except ImportError as e:
    print(f'failed to import pyilqr extension: {e}')
    exit(1)

import time

from horizon.solvers.solution import Solution
from horizon.variables import Parameter
from horizon.solvers import Solver
from horizon.problem import Problem
from horizon.functions import Function, Constraint, Residual, RecedingResidual
from typing import Dict, List
from horizon.transcriptions import integrators
import casadi as cs
import numpy as np

def option_help(pattern=""):
    """Print the iLQR options whose name or description contains pattern."""
    for row in pyilqr.optionTable():
        if pattern in row["name"] or pattern in row["doc"]:
            default = f" = {row['default']}" if row["default"] else ""
            print(f"{row['name']} ({row['type']}{default})\n    {row['doc']}")


class SolverILQR(Solver):
    
    def __init__(self, 
                 prb: Problem,
                 opts: Dict = None, *, function_manager=None,
                 dynamics=None, state_space=None) -> None:

        filtered_opts = None 
        if opts is not None:
            filtered_opts = {k: opts[k] for k in opts.keys() if k.startswith('ilqr.')}
            # A misspelled option would silently keep its default.
            for key in filtered_opts:
                pyilqr.checkOption(key)
            # The native option dictionary carries residual names as one string.
            names = filtered_opts.get('ilqr.exact_residual_hessian')
            if isinstance(names, (list, tuple, set)):
                filtered_opts['ilqr.exact_residual_hessian'] = ','.join(names)

        # Bound and inequality enforcement declared on the problem: check it
        # against the step and add the options it implies.
        from horizon import terms
        filtered_opts = terms.ilqr_options(prb, filtered_opts or {})

        # init base class
        super().__init__(prb, filtered_opts)

        # get type of abstract variables in horizon problem (SX or MX)
        abstract_casadi_type = self.prb.default_abstract_casadi_type

        # save max iter if any
        self.max_iter = self.opts.get('ilqr.max_iter', 100)
        # 0: silent, 1: one line per iteration (default), 2: also diagnostics
        self.print_level = self.opts.get('ilqr.print_level', 1)
        
        # num shooting interval
        self.N = prb.getNNodes() - 1  

        # # get integrator and compute discrete dynamics in the form (x, u, p) -> f
        # integrator_name = self.opts.get('ilqr.integrator', 'RK4')
        # dae = {'ode': self.xdot, 'x': self.x, 'p': self.u, 'quad': 0}

        # # handle parametric time
        # integrator_opt = {}

        # self.int = integrators.__dict__[integrator_name](dae, integrator_opt, self.prb.default_casadi_type)
        # if isinstance(self.dt, float):
        #     # integrator_opt['tf'] = self.dt
        #     x_int = self.int(self.x, self.u, self.dt)[0]
        #     dt_name = 'dt'
        #     time = abstract_casadi_type.sym(dt_name, 0)

        # elif isinstance(self.dt, Parameter):
        #     time = abstract_casadi_type.sym(self.dt.getName(), 1)
        #     x_int = self.int(self.x, self.u, time)[0]
        #     dt_name = self.dt.getName()
        #     pass
        # else:
        #     raise TypeError('ilqr supports only float and Parameter dt')

        # all_params = self.prb.getParameters()
        # depend_params = {}
        # for pname, p in all_params.items():
        #     if cs.depends_on(x_int, p):
        #         depend_params[pname] = p
        

        # self.dyn = cs.Function('f', 
        #                        {'x': self.x, 'u': self.u, dt_name: time, 'f': x_int, **depend_params},
        #                        ['x', 'u', dt_name] + list(depend_params.keys()), ['f']
        #                        )

        # create ilqr solver
        self.function_manager = function_manager
        self.dyn = self.prb.getIntegrator()
        if function_manager is None:
            if dynamics is not None:
                raise ValueError('A named dynamics function requires function_manager')
            self.ilqr = IterativeLQR(self.dyn, self.N, self.opts, state_space)
        else:
            if not dynamics:
                raise ValueError('Specify the registered dynamics function name')
            self.ilqr = IterativeLQR(function_manager, dynamics, self.N,
                                     self.opts, state_space)


        # should we use GN approx for residuals?
        self.use_gn = self.opts.get('ilqr.enable_gn', False)
        self._problem_constraint_functions = {}
        self._problem_inequality_functions = {}

        # set constraints, costs, bounds
        self._set_constraint()
        self._set_cost()
        self._set_bounds()
        terms.attach_ilqr(prb, self)
        for name, (l1, l2) in terms.soft_weights(prb).items():
            self.ilqr.setInequalitySoftness(name, l1, l2)
        
        # set a default iteration callback
        self.plot_iter = False
        self.xax = None 
        self.uax = None
        self.dax = None
        self.hax = None

        # empty solution dict
        self.solution_dict = dict()

        # print iteration statistics
        self.set_iteration_callback()

        # Construction registered every function with the current nodes and
        # bounds: the first solve need not rebuild them.
        self._last_structure = self._structure_signature()

    def save(self):
        if self.function_manager is not None:
            raise NotImplementedError('Native function graphs cannot be saved as a CasADi-only problem')
        data = self.prb.save()
        data['solver'] = dict()
        if isinstance(self.dt, float):
            data['solver']['dt'] = self.dt
        data['solver']['name'] = 'ilqr'
        data['solver']['opt'] = self.opts
        data['dynamics'] = self.dyn.serialize()
        return data

    
    def summary(self):
        """The problem and the iLQR options that act as modelling decisions."""
        from horizon.summary import ilqr_summary
        return ilqr_summary(self)

    def set_iteration_callback(self, cb=None):
        if cb is None:
            self.ilqr.setIterationCallback(self._iter_callback)
        else:
            self.ilqr.setIterationCallback(cb)


    def configure_rti(self) -> bool:
        self.opts['max_iter'] = 1
    
    def solve(self):
        
        # set initial state
        x0 = self.prb.getInitialState()
        xinit = self.prb.getState().getInitialGuess()

        uinit = self.prb.getInput().getInitialGuess()

        # update initial guess
        self.ilqr.setStateInitialGuess(xinit)
        self.ilqr.setInputInitialGuess(uinit)

        # self.ilqr.setIterationCallback(self._iter_callback)
        
        # update parameters
        self._set_param_values()

        # update bounds
        self._set_bounds()

        # Constraint targets and function nodes rebuild solver structures:
        # skip them when unchanged, so warm-started real-time iterations only
        # pay for the iteration itself.
        structure = self._structure_signature()
        if structure != getattr(self, "_last_structure", None):
            if getattr(self, "_native_compilation", None) is not None:
                self._native_compilation.refresh_constraints(self)

            self._refresh_problem_constraints()

            # update nodes
            self._update_nodes()
            self._last_structure = structure

        # solve
        started = time.perf_counter()
        ret = self.ilqr.solve(self.max_iter)
        elapsed = time.perf_counter() - started


        # get solution
        self.x_opt = self.ilqr.getStateTrajectory()
        self.u_opt = self.ilqr.getInputTrajectory()

        # populate solution dict
        for var in self.prb.getState().var_list:
            vname = var.getName()
            off, dim = self.prb.getState().getVarIndex(vname)
            self.solution_dict[vname] = self.x_opt[off:off+dim, :]
            
        for var in self.prb.getInput().var_list:
            vname = var.getName()
            off, dim = self.prb.getInput().getVarIndex(vname)
            self.solution_dict[vname] = self.u_opt[off:off+dim, :]

        self.solution_dict['x_opt'] = self.x_opt
        self.solution_dict['u_opt'] = self.u_opt

        history = self.ilqr.getIterationHistory()
        last = self.ilqr.getIterationResult()
        variables = {name: value for name, value in self.solution_dict.items()
                     if name not in ('x_opt', 'u_opt')}
        return Solution(success=bool(ret), status=self.ilqr.solveStatus(),
                        iterations=max((r.iter for r in history), default=-1) + 1,
                        time=elapsed, cost=last.cost,
                        constraint_violation=last.constraint_violation,
                        defect_norm=last.defect_norm, bound_violation=last.bound_violation,
                        variables=variables, history=history,
                        dt=self.dt if isinstance(self.dt, (int, float)) else None)
    
    def getSolutionDict(self):
        return self.solution_dict

    def getDt(self):
        self.dt_solution = np.zeros(self.prb.getNNodes() - 1)
        if isinstance(self.dt, float):
            for node_n in range(self.prb.getNNodes() - 1):
                self.dt_solution[node_n] = self.dt
        elif isinstance(self.dt, Parameter):
            for node_n in range(self.prb.getNNodes() - 1):
                self.dt_solution[node_n] = self.dt.getValues(node_n)

        return self.dt_solution

    def getSolutionState(self):
        return self.solution_dict['x_opt']

    def getSolutionInput(self):
        return self.solution_dict['u_opt']

    def getConstraintsValues(self):
        return self.ilqr.getConstraintsValues()

    def getCostsValues(self):
        values = self.ilqr.getCostsValues()
        if not self.opts.get('ilqr.legacy_problem_cost_scaling', False):
            for name in self.prb.function_container.getCost():
                if name in values:
                    value = np.array(values[name], copy=True)
                    value[:self.N] /= self.N
                    values[name] = value
        return values

    def print_timings(self):

        prof_info = self.ilqr.getProfilingInfo()

        # max string length
        keys = prof_info.timings.keys()

        if len(prof_info.timings) == 0:
            return
        max_len = max(len(k) for k in keys)
        
        print('\ntimings (inner):')
        for k, v in prof_info.timings.items():
            if '_inner' not in k:
                continue
            print(f'{k[:-6]:{max_len}}{np.mean(v)} us')

        print('\ntimings (iter):')
        for k, v in prof_info.timings.items():
            if '_inner' in k:
                continue
            print(f'{k:30}{np.mean(v)*1e-3} ms')

    def save_iterations(self, matfile='/tmp/ilqr_data.mat'):
        from scipy.io import savemat
        
        hist_vector = self.ilqr.getIterationHistory()
        savemat(matfile, 
        {
            'constraint_violation': [h.constraint_violation for h in hist_vector],
            'alpha': [h.alpha for h in hist_vector],
            'defect_norm': [h.defect_norm for h in hist_vector],
            'cost': [h.cost for h in hist_vector],
            'merit': [h.merit for h in hist_vector],
            'merit_der': [h.merit_der for h in hist_vector],
            'mu_f': [h.mu_f for h in hist_vector],
            'mu_c': [h.mu_c for h in hist_vector],
            'step_length': [h.step_length for h in hist_vector],
            'hxx_reg': [h.hxx_reg for h in hist_vector],
            'xtrj': [h.xtrj for h in hist_vector],
            'utrj': [h.utrj for h in hist_vector],
            'constraint_values': [h.constraint_values for h in hist_vector],
            'profiling':  self.ilqr.getProfilingInfo().timings,
            'x_opt': self.x_opt,
            'u_opt': self.u_opt,
        }, long_field_names=True)


    def _structure_signature(self):
        """Nodes of every function and targets of every constraint."""
        signature = []
        for container in (self.prb.function_container.getCost(), self.prb.function_container.getCnstr()):
            for name, fun in container.items():
                signature.append((name, tuple(int(k) for k in fun.getNodes())))
        for name, fun in self.prb.function_container.getCnstr().items():
            signature.append((name, np.asarray(fun.getLowerBounds()).tobytes(),
                              np.asarray(fun.getUpperBounds()).tobytes()))
        return signature

    def _update_nodes(self):

        for fname, f in self.prb.function_container.getCost().items():
            self.ilqr.setIndices(fname, f.getNodes())

            # print("updating cost nodes:", fname, f.getNodes())

        for fname, f in self.prb.function_container.getCnstr().items():
            self.ilqr.setIndices(fname, f.getNodes())

            # print("updating constr nodes:", fname, f.getNodes())

        self.ilqr.updateIndices()
    
    
    def _initial_state_qp(self):
        """True when inequality constraints are QP rows: of node 0's QP
        (ilqr.initial_state_qp) or of the structured QP (ilqr.step_solver = hpipm)."""
        from ._native_problem import inequalities_enabled
        return inequalities_enabled(self.opts)

    def _inequality_bounds(self, f):
        """(nodes, lb, ub) of a constraint with inequality rows, else None."""
        from ._native_problem import inequality_bounds
        return inequality_bounds(f, self.opts)

    def _set_cost(self):
        
        self._set_fun(container=self.prb.function_container.getCost(),
                set_to_ilqr=self.ilqr.setIntermediateCost, 
                outname='l')
    
    def _set_constraint(self):

        self._set_fun(container=self.prb.function_container.getCnstr(),
                set_to_ilqr=self.ilqr.setIntermediateConstraint,
                outname='h')

    def _set_bounds(self):

        xlb, xub = self.prb.getState().getBounds(node=None)
        ulb, uub = self.prb.getInput().getBounds(node=None)
        self.ilqr.setStateBounds(xlb, xub)
        self.ilqr.setInputBounds(ulb, uub)

    def _set_fun(self, container, set_to_ilqr, outname):

        # check fn in container    
        for fname, f in container.items():
            
            # give a type to f
            f: Function = f

            if getattr(self.prb, "_native_compile_active", False) and getattr(f, "_native_owners", ()):
                continue

            # get input variables for this function
            input_list = f.getVariables()
            param_list = f.getParameters()

            # fn value
            value = f.getFunction()(*input_list, *param_list)

            # set to ilqr fn could change if this is a residual
            # and we're in gn mode
            set_to_ilqr_actual = set_to_ilqr
            outname_actual = outname

            # save function value
            if isinstance(f, (Residual, RecedingResidual)) and self.use_gn:
                outname_actual = 'res'
                set_to_ilqr_actual = self.ilqr.setIntermediateResidual
            elif isinstance(f, (Residual, RecedingResidual)) and not self.use_gn:
                value = cs.sumsqr(value)

            extra_inputs, extra_names = [], []
            normalize = outname == 'l' and not self.opts.get('ilqr.legacy_problem_cost_scaling', False)
            if normalize:
                symbol_type = cs.MX if isinstance(self.x, cs.MX) else cs.SX
                scale = symbol_type.sym('horizon_problem_cost_scale')
                if isinstance(f, (Residual, RecedingResidual)) and self.use_gn:
                    value = np.sqrt(2)*scale*value
                else:
                    value = scale**2*value
                extra_inputs = [scale]
                extra_names = ['horizon_problem_cost_scale']

            # A constraint with inequality bounds goes whole to the QP of node 0
            # (equality rows are rows with lb = ub there).
            if outname == 'h' and self._initial_state_qp():
                bounds = self._inequality_bounds(f)
                if bounds is not None:
                    nodes, lower, upper = bounds
                    ineq_function = cs.Function(fname,
                                                [self.x, self.u] + param_list, [value],
                                                ['x', 'u'] + [p.getName() for p in param_list], ['h'])
                    self.ilqr.setInequalityConstraint(nodes, ineq_function, lower, upper)
                    self._problem_inequality_functions[fname] = (f, ineq_function)
                    continue
            l = cs.Function(fname,
                            [self.x, self.u] + param_list + extra_inputs, [value],
                            ['x', 'u'] + [p.getName() for p in param_list] + extra_names,
                            [outname_actual])
            if outname == 'h':
                from ._native_problem import NativeCompilation
                targets = NativeCompilation._targets(f)
                set_to_ilqr_actual(f.getNodes(), l, targets)
                self._problem_constraint_functions[fname] = (f, l)
            else:
                set_to_ilqr_actual(f.getNodes(), l)
            if normalize:
                self.ilqr.setParameterValue('horizon_problem_cost_scale',
                    np.r_[np.full(self.N, np.sqrt(self.N)), 1.][None, :])

    def _refresh_problem_constraints(self):
        from ._native_problem import NativeCompilation
        for function, compiled in self._problem_constraint_functions.values():
            self.ilqr.setIntermediateConstraint(function.getNodes(), compiled,
                                               NativeCompilation._targets(function))
        for function, compiled in self._problem_inequality_functions.values():
            bounds = self._inequality_bounds(function)
            if bounds is None:
                raise ValueError(f"constraint '{function.getName()}' was an inequality of the "
                                 "QP and cannot become an equality between solves")
            nodes, lower, upper = bounds
            self.ilqr.setInequalityConstraint(nodes, compiled, lower, upper)

    def _set_param_values(self):


        # apparently ilqr creates the parameters with dimensions: par_dim x n+1
        # generally speaking, this is not necessarily true
        params = self.prb.var_container.getParList()

        for p in params:
            # todo small hack:
            #  the parameters inside the ilqr are defined on ALL nodes
            #  horizon allows to define parameters only on desired nodes
            #  so i'm masking the parameter values with a matrix of nan of N+1 dimension
            p_vals_temp = p.getValues()
            p_vals = np.empty((p.getDim(), self.N+1))
            p_vals[:] = np.nan
            p_vals[:, p.getNodes()] = p_vals_temp
            np.set_printoptions(suppress=True, precision=4, linewidth=2000)
            # print('setting parameter value: ', p.getName(), '\n', p_vals)
            self.ilqr.setParameterValue(p.getName(), p_vals)

        if isinstance(self.prb.getDt(), Parameter):
            self.ilqr.setParameterValue('dt', self.prb.getDt().getValues())
            # print('setting dt:', self.prb.getDt().getValues())
        elif getattr(self, "_native_compilation", None) is None:
            # Native problems bake a constant dt into their graphs.
            self.ilqr.setParameterValue('dt', np.full((1, self.N + 1), self.prb.getDt()))
            # print('setting dt:', np.full((1, self.N + 1), self.prb.getDt()))

    
    def _iter_callback(self, fpres):
        if self.print_level < 1:
            return

        if not fpres.accepted:
            return
            print('-', end='', flush=True)
        else:
            print('*', end='', flush=True)
            
        fpres.print()
        # print(f'il male è {fpres.constraint_values[0]} + {np.linalg.norm(fpres.defect_values[:, 0])}')

        if self.plot_iter:
            from matplotlib import pyplot as plt

            if self.dax is None:
                _, (self.dax, self.hax) = plt.subplots(2)
                self.dax.set_yscale('log')
                self.hax.set_yscale('log')
                
                plt.sca(self.dax)
                self.dline = plt.plot(np.linalg.norm(fpres.defect_values, axis=0), '-o')[0]
                plt.grid()
                plt.title(f'Dynamics gaps (iter {fpres.iter})')
                plt.xlabel('Node [-]')
                plt.ylabel('Gap')
                plt.legend([f'd{i}' for i in range(self.nx)])
                
                plt.sca(self.hax)
                self.hline = plt.plot(fpres.constraint_values, '-o')[0]
                plt.grid()
                plt.title(f'Constraint violation (iter {fpres.iter})')
                plt.xlabel('Node [-]')
                plt.ylabel('Constraint 1-norm')
                plt.tight_layout()
                plt.ion()
                plt.show()


            self.dline.set_ydata(np.linalg.norm(fpres.defect_values, axis=0))
            self.hline.set_ydata(fpres.constraint_values)
            self.dax.relim()
            self.hax.relim()
            self.dax.autoscale_view()
            self.hax.autoscale_view()
            plt.pause(0.01)
            plt.waitforbuttonpress()

