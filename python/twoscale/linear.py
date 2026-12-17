# Copyright (C) 2026 - Alexis Salzman, Ecole Centrale de Nantes
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
"""module that provides TwoScale linear solvers tools."""

import importlib

_ts_dolfinx_exist = False
try:
    importlib.import_module("twoscale.ts_cpp.dolfinx")
    _ts_dolfinx_exist = True
except ImportError:
    print("Twoscale dolfinx implementation not available")
    print("For now no other implementation exist")

if _ts_dolfinx_exist:
    print("Use Twoscale dolfinx implementation")
    import ufl
    from twoscale import core
    from twoscale import util
    from dolfinx import mesh
    from dolfinx import la
    from dolfinx import cpp as dolfinx_cpp
    from dolfinx.fem import Function
    from dolfinx.fem import petsc
    from dolfinx.fem import forms
    from dolfinx.fem import functionspace
    from dolfinx.fem import FunctionSpace
    from dolfinx.fem import create_interpolation_data
    from dolfinx.fem.bcs import DirichletBC
    import dolfinx_mpc
    from dolfinx_mpc.multipointconstraint import MultiPointConstraint
    from petsc4py import PETSc
    from petsc4py import typing as petsc_typing
    import typing

    import pyvista as pv
    import numpy as np

    # =================================================================
    class TSProblem:
        """TSProblem class to generate/update/initialize/solve a problem that use Twoscale solver for its resolution"""

        __monitor_mem = False  # no memory monitoring by default
        __monitor_elapse = False  # no elapse time monitoring by default

        __slots__ = (
            "A",
            "B",
            "cm",
            "info_mem",
            "mpc",
            "nb",
            "owned_dofs",
            "pm",
            "process_mem",
            "solf",
            "sj",
            "timers",
        )

        def __del__(self):
            """
            Delete TSProblem instance
            """
            # clean solf (reference can stay active)
            self.solf = None
            # delete remaining object
            self.clear()

        def clear(self):
            """
            Clean TSProblem instance
            """
            # output stat
            if self.__monitor_mem:
                info_end = self.process_mem.memory_full_info()
                print(f"{'=' * 44}")
                print(f"TSProblem statistic{' ' * 23}==")
                print(f" * Memory allocated so far:{' ' * 15}==")
                print(
                    f"   - vms {(info_end.vms - self.info_mem.vms) / 1024**3:8.2f} GB{' ' * 22}=="
                )
                print(
                    f"   - rss {(info_end.rss - self.info_mem.rss) / 1024**3:8.2f} GB{' ' * 22}=="
                )
                print(
                    f"   - uss {(info_end.uss - self.info_mem.uss) / 1024**3:8.2f} GB{' ' * 22}=="
                )
                print(
                    f"   - pss {(info_end.pss - self.info_mem.pss) / 1024**3:8.2f} GB{' ' * 22}=="
                )
                if not self.__monitor_elapse:
                    print(f"{'=' * 44}", flush=True)
                else:
                    print(f"{' ' * 42}==")
            if self.__monitor_elapse:
                self.timers["Life"].stop()
                if not self.__monitor_mem:
                    print(f"{'=' * 44}")
                    print(f"TSProblem statistic{' ' * 23}==")
                print(f" * Elapsed time:{' ' * 26}==")
                ref = 100.0 / self.timers["Life"].elapsed().total_seconds()
                for name, timer in self.timers.items():
                    print(
                        f"{name:23.23}:{timer.elapsed().total_seconds():8.2f} ({timer.elapsed().total_seconds() * ref:5.1f}%) =="
                    )
                print(f"{'=' * 44}", flush=True)

            # explicit removal of pm,cm before petsc destroy
            for s in ("cm", "pm"):
                o = getattr(self, s, None)
                if o is not None:
                    del o
                    setattr(self, s, None)
            # petsc destroy
            for s in ("A", "B"):
                o = getattr(self, s, None)
                if o is not None:
                    o.destroy()
                    setattr(self, s, None)

        def generate(
            self,
            sj_: core.scaleJump,
            fine_space: FunctionSpace,
            coarse_space: FunctionSpace,
            a: ufl.Form,
            b: ufl.Form,
            mpc_: typing.Optional[MultiPointConstraint] = None,
            bcf: list[DirichletBC] = [],
            bcc: list[DirichletBC] = [],
            with_bc: bool = False,
        ):
            """
            Generate TS problem by creating :
                    * fine scale system
                    * coarse manager to update coarse enriched system from current fine scale approximation
                    * patch manager to update patch solution from current fine scale approximation

            :param sj_: The scale jump describing the two scale
            :param fine_space: The space describing fine scale discretization related to fine scale linear problem
            :param coarse_space: The space describing coarse scale discretization related to coarse scale linear problem
            :param a: bilinear form of the fine scale system
            :type a: ufl expression
            :param b: linear form of the fine scale system
            :type b: ufl expression
            :param mpc_: The multi point constraint, if any, used to create fine_space and created from a call to core.generateMPC with sj.
            :type mpc_: `MultiPointConstraint <https://jsdokken.com/dolfinx_mpc/docs/api.html#dolfinx_mpc.MultiPointConstraint>`_ or None
            :param bcf: Dirichlet boundary condition to apply to the fine scale system
            :type bcf: list of DirichletBC object
            :param bcc: Dirichlet boundary condition to apply to the coarse scale system
            :type bcc: list of DirichletBC object
            :param with_bc: fine boundary condition used in patches problem (True) or not (False)
            :type with_bc: bool

            """
            if self.__monitor_mem:
                import os
                import gc

                try:
                    import psutil
                except Exception:
                    self.__monitor_mem = False
                    print("psutil is required to monitor memory")
                    print("Add this module")
                    print("monitoring memory is deactivated")
                    pass

                if self.__monitor_mem:
                    print(f"Garbage collector forced to collect: {gc.collect()} ")
                    # Linux/glibc only
                    try:
                        import ctypes

                        print("libc forced to release memory")
                        ctypes.CDLL("libc.so.6").malloc_trim(0)
                    except Exception:
                        pass

                    self.process_mem = psutil.Process(os.getpid())
                    self.info_mem = self.process_mem.memory_full_info()

            if self.__monitor_elapse:
                from dolfinx import common

                self.timers = {
                    "Life": common.Timer("t1"),
                    "Assembly": common.Timer("t2"),
                    "coarseManager crea": common.Timer("t3"),
                    "coarse crea": common.Timer("t4"),
                    "patchManager crea": common.Timer("t5"),
                    "classify": common.Timer("t6"),
                    "patches crea": common.Timer("t7"),
                    "fine BC elim": common.Timer("t8"),
                    "initApproxWithCoarseSolve": common.Timer("t9"),
                    "residual+norm": common.Timer("t10"),
                    "residual+norm+acc": common.Timer("t11"),
                    "patches solve": common.Timer("t12"),
                    "reset coarse std": common.Timer("t13"),
                    "update operator": common.Timer("t14"),
                    "reset coarse enr": common.Timer("t15"),
                    "coarse solve": common.Timer("t15"),
                    "coarse std": common.Timer("t16"),
                }
                # Stop timers initially (they start at construction)
                for timer in self.timers.values():
                    timer.stop()
                # start instance life elpase time
                self.timers["Life"].start()

            # check coherance with mpc
            do_mpc = sj_.needs_mpc
            if do_mpc and mpc_ is None:
                raise RuntimeError(
                    "scale jump provided expect mpc creation and you provide no mpc !"
                )

            # save scaljump in class
            self.sj = sj_
            # save mpc in class
            self.mpc = mpc_

            # generate form for assembly
            # TODO compiler_option and jit not provided for now
            forma = forms.form(a, dtype=PETSc.ScalarType)
            formb = forms.form(b, dtype=PETSc.ScalarType)

            if self.__monitor_elapse:
                self.timers["Assembly"].start()
            if do_mpc:
                # generate mpc matrix
                pattern = dolfinx_mpc.create_sparsity_pattern(forma, self.mpc)
                pattern.finalize()
                self.A = dolfinx_cpp.la.petsc.create_matrix(
                    self.mpc.function_space.mesh.comm, pattern
                )
                # generate rhs
                self.B = la.petsc.create_vector(
                    [
                        (
                            self.mpc.function_space.dofmap.index_map,
                            self.mpc.function_space.dofmap.index_map_bs,
                        )
                    ]
                )
                # Assemble matrix
                self.A.zeroEntries()
                dolfinx_mpc.assemble_matrix(forma, self.mpc, A=self.A)
                self.A.assemble()
                # Assemble rhs
                with self.B.localForm() as b_loc:
                    b_loc.set(0)
                dolfinx_mpc.assemble_vector(formb, self.mpc, b=self.B)
                self.B.ghostUpdate(
                    addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE
                )
                # solution field at fine scale
                self.solf = Function(self.mpc.function_space, name="sol_fine_ts")
            else:
                # generate matrix
                self.A = petsc.create_matrix(forma)
                # generate rhs
                self.B = petsc.create_vector(formb.function_spaces)
                # Assemble matrix
                self.A.zeroEntries()
                petsc.assemble_matrix(self.A, forma)
                self.A.assemble()
                # Assemble rhs
                with self.B.localForm() as b_loc:
                    b_loc.set(0)
                petsc.assemble_vector(self.B, formb)
                self.B.ghostUpdate(
                    addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE
                )
                # solution field at fine scale
                self.solf = Function(fine_space, name="sol_fine_ts")

            if self.__monitor_elapse:
                self.timers["Assembly"].stop()

            # B norm for relative residual
            self.nb = self.B.norm()

            if self.__monitor_elapse:
                self.timers["coarseManager crea"].start()

            # generate coarseManager to deal with enriched problem at coarse scale
            self.cm = core.generateCoarseManager(
                self.sj, fine_space, coarse_space, self.mpc, bcc
            )

            if self.__monitor_elapse:
                self.timers["coarseManager crea"].stop()
                self.timers["coarse std"].start()

            # generate standard part of the coarse enriched problem from fine linear assembled system
            self.cm.setStdCoarse(self.A, self.B)

            if self.__monitor_elapse:
                self.timers["coarse std"].stop()
                self.timers["patchManager crea"].start()

            # generate patchManager to deal with patches problem at fine scale
            self.pm = core.generatePatchManager(self.sj, fine_space)

            if self.__monitor_elapse:
                self.timers["patchManager crea"].stop()

            # identify local row set by Dirichlet bc
            owned_dofs = []
            for bc in bcf:
                dofs, pos = bc.dof_indices()
                owned_dofs.extend(dofs[:pos])
            self.owned_dofs = np.unique(np.asarray(owned_dofs, dtype=np.int32))

            # generate patches problem from fine linear assembled system without Dirichlet BC eliminated
            if not with_bc:
                if self.__monitor_elapse:
                    self.timers["patches crea"].start()
                self.pm.generateProblems(self.A, self.B)
                if self.__monitor_elapse:
                    self.timers["patches crea"].stop()
            # generate patches problem from fine linear assembled system with Dirichlet BC eliminated
            else:
                if self.__monitor_elapse:
                    self.timers["fine BC elim"].start()

                # temporarily copy system
                AD = self.A.copy()
                BD = self.B.copy()

                # Apply Dirichlet BC to the system
                X = BD.duplicate(0.0)
                for bc in bcf:
                    bc.set(X.array_w)
                bs = fine_space.dofmap.index_map_bs
                components = self.owned_dofs % bs
                local = self.owned_dofs / bs
                rows = np.unique(
                    np.asarray(
                        (fine_space.dofmap.index_map.local_to_global(local)) * bs
                        + components,
                        dtype=PETSc.IntType,
                    )
                )
                X.ghostUpdate(
                    addv=PETSc.InsertMode.INSERT_VALUES, mode=PETSc.ScatterMode.FORWARD
                )
                if do_mpc:
                    # considering that mpc are only related to hanging nodes elimination and that no Dirchlet BC are
                    # applied to master nodes, we can use same petsc function as the non mpc case. This test is kept
                    # to remember that this is related to assertions that are not checked.
                    AD.zeroRowsColumns(rows, diag=1.0, x=X, b=BD)
                    # possible hint for alternate implementation
                    # dolfinx_mpc.apply_lifting(self.B, [forma], [bcf], self.mpc)
                    # self.B.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
                    # petsc.set_bc(self.B, bcf)
                else:
                    # eliminate bc row/column of A using Petsc equivalent function of Fenicsx internal treatement at kernel level
                    # also do the equivalent of apply_lifting
                    AD.zeroRowsColumns(rows, diag=1.0, x=X, b=BD)

                if self.__monitor_elapse:
                    self.timers["fine BC elim"].stop()
                    self.timers["patches crea"].start()

                # generate patch problems
                self.pm.generateProblems(AD, BD)

                if self.__monitor_elapse:
                    self.timers["patches crea"].stop()

                # cleaning
                AD.destroy()
                BD.destroy()
                X.destroy()

        def update(
            self,
        ):
            """
            Update TS problem by :
                    * updating patch manager to take into acount changes ( some patch might change )
            """
            return False

        def initApproxWithCoarseSolve(
            self,
            a_c,
            b_c,
            bcc: list[DirichletBC] = [],
            petsc_options: dict | None = None,
        ):
            """
            Create coarse non enriched system and  solve it. Then set a first approximate solution at fine scale based on this solution

            :param a_c: bilinear form of the coarse non enriched scale system
            :type a_c: ufl expression
            :param b_c: linear form of the coarse non enriched scale system
            :type b: ufl expression
            :param bcc: Dirichlet boundary condition to apply to the coarse non enriched scale system
            :type bcc: list of DirichletBC object
            :param bcc: Dirichlet boundary condition to apply to the coarse non enriched scale system
            :param petsc_options: Options used for the PC (pre-conditioner) used in the underlying PETSc KSP solver instance that use PC_ONLY .
            :return: The solution of the coarse non enriched solution
            """
            if self.__monitor_elapse:
                self.timers["initApproxWithCoarseSolve"].start()
            # set coarse non enriched problem
            problemc = petsc.LinearProblem(
                a_c,
                b_c,
                bcs=bcc,
                petsc_options=petsc_options,
                petsc_options_prefix="c",
            )
            # solve system
            dispc = problemc.solve()

            # initialize solf using coarse non enriched field solution
            self.cm.projectStdCoarse(dispc, self.solf)

            if self.__monitor_elapse:
                self.timers["initApproxWithCoarseSolve"].stop()

            # return coarse non enriched solution
            return dispc

        def solve(
            self,
            efunc: core.enrichedFunction,
            itmx=10,
            eps=1.0e-3,
        ):
            """
            Solve problem by looping on scales

            :param efunc: The enriched function functor that transform patch solution into a enriched
             function (i.g. shifting field to force enriched dof to be null)
            :param itmx: The maximum number of iteration to compute
            :type itmx: int
            :param eps: The target precision for  relative residual value to be considered as null
            :type eps: floating point value
            """

            # obtaine PETSc solf
            xf = self.solf.x.petsc_vec

            # compute initial relative residual : |res|/|b|
            if self.__monitor_elapse:
                self.timers["residual+norm"].resume()
            R = self.B.duplicate()
            r_array = R.getArray()
            self.A.mult(xf, R)
            R.aypx(-1.0, self.B)
            R.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
            r_array[self.owned_dofs] = 0.0
            ra = R.norm()
            if self.__monitor_elapse:
                self.timers["residual+norm"].stop()
            hrb = [ra / self.nb]
            # compute initial relative residual : |res|/|res0|
            nr = ra
            hrr = [1.0]
            # use max
            nm = max(self.nb, nr)
            epsr = nm * eps

            # enter the loop
            i = 0
            while i < itmx and ra > epsr:
                if self.__monitor_elapse:
                    self.timers["patches solve"].resume()
                self.pm.solveProblems(self.solf)
                if self.__monitor_elapse:
                    self.timers["patches solve"].stop()
                    self.timers["reset coarse std"].resume()
                self.cm.resetCoarseToStd()
                if self.__monitor_elapse:
                    self.timers["reset coarse std"].stop()
                    self.timers["update operator"].resume()
                self.cm.updateEnrichedOperator(self.pm, efunc)
                if self.__monitor_elapse:
                    self.timers["update operator"].stop()
                    self.timers["reset coarse enr"].resume()
                self.cm.updateEnrichCoarse(self.A, self.B)
                if self.__monitor_elapse:
                    self.timers["reset coarse enr"].stop()
                    self.timers["coarse solve"].resume()
                self.cm.solve(self.solf)
                if self.__monitor_elapse:
                    self.timers["coarse solve"].stop()
                    self.timers["residual+norm"].resume()
                self.A.mult(xf, R)
                R.aypx(-1.0, self.B)
                R.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
                r_array[self.owned_dofs] = 0.0
                ra = R.norm()
                if self.__monitor_elapse:
                    self.timers["residual+norm"].stop()
                hrb.append(ra / self.nb)
                hrr.append(ra / nr)
                i = i + 1

            if not (self.mpc is None):
                self.solf.x.scatter_forward()
                self.mpc.backsubstitution(self.solf)

            return self.solf, ra, nm, i, hrb, hrr

        @classmethod
        def monitorMem(cls, enable=True):
            cls.__monitor_mem = enable

        @classmethod
        def monitorElapse(cls, enable=True):
            cls.__monitor_elapse = enable

    # =================================================================
    def residual(A: PETSc.Mat, b: PETSc.Vec, x: PETSc.Vec, nb: petsc_typing.Scalar):
        """
        Function to compute the relative residual of the linear problem A.x=b provided as argument.


        :param A: The matrix of the system
        :type A: Petsc Mat
        :param b: The right hand side vector of the system
        :type b: Petsc Vec
        :param x: The solution vector of the system (i.e. :math:`x=A^{-1}.b`)
        :type x: Petsc Vec
        :param nb: The value to resize the norm and make it relative. In general it is expected to be the norm of b.
        :type nb: PetscScalar
        :return: The relative norm of the residual: :math:`\\frac{|A.x-b|}{nb}`
        :rtype: PetscScalar

        """
        R = b.duplicate()
        A.mult(x, R)
        # vi=PETSc.Viewer()
        # print("resi R0 vector")
        # vi(R)
        # print("resi b vector")
        # vi(b)
        # print("resi x vector")
        # vi(x)
        R.aypx(-1.0, b)
        # print("resi R vector")
        # vi(R)
        return R.norm() / nb

    # =================================================================
    def linearBasicLoop(
        sj: core.scaleJump,
        fine_space: FunctionSpace,
        Aff: PETSc.Mat,
        ADff: PETSc.Mat,
        Bf: PETSc.Vec,
        BDf: PETSc.Vec,
        efunc: core.enrichedFunction,
        enriched_field: Function,
        mpc: typing.Optional[MultiPointConstraint] = None,
        bc: list[DirichletBC] = [],
        itmx=10,
        eps=1.0e-3,
    ):
        """
        Function to solve a linear problem by looping in between scale with the twoscale approach


        :param sj: The scale jump describing the two scale
        :param fine_space: The space describing fine scale discretization related to fine scale linear problem
        :param Aff: The fine scale assembled matrix
        :param ADff: The fine scale assembled matrix with fine Dirichlet boundary condition eliminated
        :param Bf: The fine scale assembled rhs
        :param BDf: The fine scale assembled rhs with fine Dirichlet boundary condition eliminated treated
        :param efunc: The enriched function functor that transform patch solution into a enriched
             function (i.g. shifting field to force enriched dof to be null)
        :param enriched_field: The field describing enriched field at coarse scale. The associate linear problem
             is managed by coarseManager object
        :type enriched_field: `Function <https://docs.fenicsproject.org/dolfinx/v0.9.0/python/generated/dolfinx.fem.html#dolfinx.fem.Function>`_
        :param mpc: The multi point constraint, if any, used to create fine_space and created from a call to core.generateMPC with sj.
        :type mpc: `MultiPointConstraint <https://jsdokken.com/dolfinx_mpc/docs/api.html#dolfinx_mpc.MultiPointConstraint>`_ or None
        :param bc: The list of boundary conditions applied to system at coarse level
        :type bc: list of `DirichletBC <https://docs.fenicsproject.org/dolfinx/v0.9.0/python/generated/dolfinx.fem.html#dolfinx.fem.DirichletBC>`_
        :param itmx: The maximum number of iteration to compute
        :type itmx: int
        :param eps: The target precision for  relative residual value to be considered as null
        :type eps: floating point value

        :return: the field describing fine scale function related to fine scale resolution by the twoScale solver,
                             the last residual computed
                             the number of iteration done in the loop
                             the history of residual evolution
        :rtype: tuple Function,float,int,list[float]
        """
        # check coherance with mpc
        do_mpc = sj.needs_mpc
        if do_mpc and mpc is None:
            raise RuntimeError(
                "scale jump provided expect mpc creation and you provide no mpc !"
            )

        # solution field at fine scale
        if do_mpc:
            solf = Function(mpc.function_space, name="sol_fine_ts")
        else:
            solf = Function(fine_space, name="sol_fine_ts")

        # generate coarseManager to deal with enriched problem at coarse scale
        stage = PETSc.Log.Stage("generateCM")
        stage.push()
        cm = core.generateCoarseManager(
            sj, fine_space, enriched_field.function_space, mpc, bc
        )
        stage.pop()
        # generate patchManager to deal with patches problem at fine scale
        stage = PETSc.Log.Stage("generatePM")
        stage.push()
        pm = core.generatePatchManager(sj, fine_space)
        stage.pop()

        # generate patches problem from fine linear assembled system with Dirichlet BC eliminated
        stage = PETSc.Log.Stage("genprbPM")
        stage.push()
        pm.generateProblems(ADff, BDf)
        stage.pop()

        # generate standard part of the coarse enriched problem from fine linear assembled system
        stage = PETSc.Log.Stage("genstdCM")
        stage.push()
        cm.setStdCoarse(Aff, Bf)
        stage.pop()

        # obtaine PETSc solf
        xf = solf.x.petsc_vec

        # initialize twoscale loop by setting solf using standard part of the coarse enriched
        # field guess given by the user in enriched_field
        cm.projectStdCoarse(enriched_field, solf)

        # compute initial relative residual : |res|/|b|
        nb = BDf.norm()
        ra = residual(ADff, BDf, xf, 1.0)
        hrb = [ra / nb]
        # compute initial relative residual : |res|/|res0|
        nr = ra
        hrr = [1.0]
        # use max
        nm = max(nb, nr)
        epsr = nm * eps

        # enter the loop
        stage1 = PETSc.Log.Stage("solvePM")
        stage2 = PETSc.Log.Stage("resetCM")
        stage3 = PETSc.Log.Stage("PEupdateCM")
        stage4 = PETSc.Log.Stage("updateCM")
        stage5 = PETSc.Log.Stage("solveCM")
        stage6 = PETSc.Log.Stage("residual")
        i = 0
        while i < itmx and ra > epsr:
            stage1.push()
            pm.solveProblems(solf)
            stage1.pop()
            stage2.push()
            cm.resetCoarseToStd()
            stage2.pop()
            stage3.push()
            cm.updateEnrichedOperator(pm, efunc)
            stage3.pop()
            stage4.push()
            cm.updateEnrichCoarse(Aff, Bf)
            stage4.pop()
            stage5.push()
            cm.solve(solf)
            stage5.pop()
            stage6.push()
            ra = residual(ADff, BDf, xf, 1.0)
            stage6.pop()
            hrb.append(ra / nb)
            hrr.append(ra / nr)
            i = i + 1

        if do_mpc:
            solf.x.scatter_forward()
            mpc.backsubstitution(solf)

        return solf, ra, nm, i, hrb, hrr

    # =================================================================
    def linearBasicLoopEimp(
        sj: core.scaleJump,
        fine_space: FunctionSpace,
        Aff: PETSc.Mat,
        ADff: PETSc.Mat,
        Bf: PETSc.Vec,
        BDf: PETSc.Vec,
        efunc: core.enrichedFunction,
        enriched_field: Function,
        mpc: typing.Optional[MultiPointConstraint] = None,
        bc: list[DirichletBC] = [],
        itswitch=4,
        itmx=10,
        eps=1.0e-3,
    ):
        """
         Function to solve a linear problem by looping in between scale with the twoscale approach
         At a specific iteration the enriched dofs are all set to 1 considering that enrichment functions
         are sufficiently representative of the phenomena so that enriched dof fluctuation can be ignored
         at coarse level.

        :note: This function can only be used when enrichment function is shifted because its only in this case
        that enriched dofs converge to one.


         :param sj: The scale jump describing the two scale
         :param fine_space: The space describing fine scale discretization related to fine scale linear problem
         :param Aff: The fine scale assembled matrix
         :param ADff: The fine scale assembled matrix with fine Dirichlet boundary condition eliminated
         :param Bf: The fine scale assembled rhs
         :param BDf: The fine scale assembled rhs with fine Dirichlet boundary condition eliminated treated
         :param efunc: The enriched function functor that transform patch solution into a enriched
              function (i.g. shifting field to force enriched dof to be null)
         :param enriched_field: The field describing enriched field at coarse scale. The associate linear problem
              is managed by coarseManager object
         :type enriched_field: `Function <https://docs.fenicsproject.org/dolfinx/v0.9.0/python/generated/dolfinx.fem.html#dolfinx.fem.Function>`_
         :param mpc: The multi point constraint, if any, used to create fine_space and created from a call to core.generateMPC with sj.
         :type mpc: `MultiPointConstraint <https://jsdokken.com/dolfinx_mpc/docs/api.html#dolfinx_mpc.MultiPointConstraint>`_ or None
         :param itswitch: The maximum number of iteration to compute without imposing enriched dofs to one
         :type itswitch: int
         :param itmx: The maximum number of iteration to compute
         :type itmx: int
         :param eps: The target precision for  relative residual value to be considered as null
         :type eps: floating point value

         :return: the field describing fine scale function related to fine scale resolution by the twoScale solver,
                              the last residual computed
                              the number of iteration done in the loop
                              the history of residual evolution
         :rtype: tuple Function,float,int,list[float]
        """
        # check coherance with mpc
        do_mpc = sj.needs_mpc
        if do_mpc and mpc is None:
            raise RuntimeError(
                "scale jump provided expect mpc creation and you provide no mpc !"
            )

        # solution field at fine scale
        if do_mpc:
            solf = Function(mpc.function_space, name="sol_fine_ts")
        else:
            solf = Function(fine_space, name="sol_fine_ts")

        # generate coarseManager to deal with enriched problem at coarse scale
        stage = PETSc.Log.Stage("generateCMI")
        stage.push()
        cm = core.generateCoarseManager(
            sj, fine_space, enriched_field.function_space, mpc, bc
        )
        stage.pop()
        # generate patchManager to deal with patches problem at fine scale
        stage = PETSc.Log.Stage("generatePMI")
        stage.push()
        pm = core.generatePatchManager(sj, fine_space)
        stage.pop()

        # generate patches problem from fine linear assembled system with Dirichlet BC eliminated
        stage = PETSc.Log.Stage("genprbPMI")
        stage.push()
        pm.generateProblems(ADff, BDf)
        stage.pop()

        # generate standard part of the coarse enriched problem from fine linear assembled system
        stage = PETSc.Log.Stage("genstdCMI")
        stage.push()
        cm.setStdCoarse(Aff, Bf, True)
        stage.pop()

        # obtaine PETSc solf
        xf = solf.x.petsc_vec

        # initialize twoscale loop by setting solf using standard part of the coarse enriched
        # field guess given by the user in enriched_field
        cm.projectStdCoarse(enriched_field, solf)

        # compute initial relative residual : |res|/|b|
        nb = BDf.norm()
        ra = residual(ADff, BDf, xf, 1.0)
        hrb = [ra / nb]
        # compute initial relative residual : |res|/|res0|
        nr = ra
        hrr = [1.0]
        # use max
        nm = max(nb, nr)
        epsr = nm * eps

        # enter the loop
        stage1 = PETSc.Log.Stage("solvePMI")
        stage2 = PETSc.Log.Stage("resetCMI")
        stage3 = PETSc.Log.Stage("PEupdateCMI")
        stage4 = PETSc.Log.Stage("updateCMI")
        stage5 = PETSc.Log.Stage("solveCMI")
        stage6 = PETSc.Log.Stage("residualI")
        stage7 = PETSc.Log.Stage("updateEImpCMI")
        stage8 = PETSc.Log.Stage("solveEImpCMI")
        i = 0
        while i < itmx and ra > epsr:
            stage1.push()
            pm.solveProblems(solf)
            stage1.pop()
            stage2.push()
            cm.resetCoarseToStd()
            stage2.pop()
            stage3.push()
            cm.updateEnrichedOperator(pm, efunc)
            stage3.pop()
            if i > itswitch:
                stage7.push()
                cm.updateEImp()
                stage7.pop()
                stage8.push()
                cm.solveEImp(solf)
                stage8.pop()
            else:
                stage4.push()
                cm.updateEnrichCoarse(Aff, Bf)
                stage4.pop()
                stage5.push()
                cm.solve(solf)
                stage5.pop()
            stage6.push()
            ra = residual(ADff, BDf, xf, 1.0)
            stage6.pop()
            hrb.append(ra / nb)
            hrr.append(ra / nr)
            i = i + 1

        if do_mpc:
            solf.x.scatter_forward()
            mpc.backsubstitution(solf)

        return solf, ra, nm, i, hrb, hrr

    # =================================================================
    def linearBasicLoopVideo(
        filename: str,
        scale,
        sj: core.scaleJump,
        fine_space: FunctionSpace,
        Aff: PETSc.Mat,
        ADff: PETSc.Mat,
        Bf: PETSc.Vec,
        BDf: PETSc.Vec,
        efunc: core.enrichedFunction,
        enriched_field: Function,
        mpc: typing.Optional[MultiPointConstraint] = None,
        bc: list[DirichletBC] = [],
        itmx=10,
        eps=1.0e-3,
        camera=None,
        patch=False,
    ):
        """
        Function to solve a linear problem by looping in between scale with the twoscale approach
        It works like linearBasicLoop but generate a gif movie file and thus should only be used
        for debugging or ilustration but not for real life application.


        :param filename: The name of the gif file to create
        :param scale: scaling factor of the deformed mesh by the field
        :param sj: The scale jump describing the two scale
        :param fine_space: The space describing fine scale discretization related to fine scale linear problem
        :param Aff: The fine scale assembled matrix
        :param ADff: The fine scale assembled matrix with fine Dirichlet boundary condition eliminated
        :param Bf: The fine scale assembled rhs
        :param BDf: The fine scale assembled rhs with fine Dirichlet boundary condition eliminated treated
        :param efunc: The enriched function functor that transform patch solution into a enriched
             function (i.g. shifting field to force enriched dof to be null)
        :param enriched_field: The field describing enriched field at coarse scale. The associate linear problem
             is managed by coarseManager object
        :type enriched_field: `Function <https://docs.fenicsproject.org/dolfinx/v0.9.0/python/generated/dolfinx.fem.html#dolfinx.fem.Function>`_
        :param mpc: The multi point constraint, if any, used to create fine_space and created from a call to core.generateMPC with sj.
        :type mpc: `MultiPointConstraint <https://jsdokken.com/dolfinx_mpc/docs/api.html#dolfinx_mpc.MultiPointConstraint>`_ or None
        :param itmx: The maximum number of iteration to compute
        :type itmx: int
        :param eps: The target precision for  relative residual value to be considered as null
        :type eps: floating point value

        :return: the field describing fine scale function related to fine scale resolution by the twoScale solver,
                             the last residual computed
                             the number of iteration done in the loop
        :rtype: tuple Function,float,int
        """
        # check coherance with mpc
        do_mpc = sj.needs_mpc
        if do_mpc and mpc is None:
            raise RuntimeError(
                "scale jump provided expect mpc creation and you provide no mpc !"
            )

        # solution field at fine scale
        if do_mpc:
            solf = Function(mpc.function_space, name="sol_fine_ts")
            ds = Function(mpc.function_space, name="delta_sol_fine_ts")
            if patch:
                patch_field = Function(mpc.function_space, name="patches")
        else:
            solf = Function(fine_space, name="sol_fine_ts")
            ds = Function(fine_space, name="delta_sol_fine_ts")
            if patch:
                patch_field = Function(fine_space, name="patches")

        # generate coarseManager to deal with enriched problem at coarse scale
        stage = PETSc.Log.Stage("generateCMV")
        stage.push()
        cm = core.generateCoarseManager(
            sj, fine_space, enriched_field.function_space, mpc, bc
        )
        stage.pop()
        # generate patchManager to deal with patches problem at fine scale
        stage = PETSc.Log.Stage("generatePMV")
        stage.push()
        pm = core.generatePatchManager(sj, fine_space)
        stage.pop()

        # generate patches problem from fine linear assembled system with Dirichlet BC eliminated
        pm.generateProblems(ADff, BDf)

        # for patches output
        if patch:
            list_seq = range(pm.numberOfSequence)
            domain = sj.getFineMesh
            dim = domain.topology.dim
            topoc = sj.getCoarseMesh.topology
            adj = topoc.connectivity(0, dim)

        # generate standard part of the coarse enriched problem from fine linear assembled system
        cm.setStdCoarse(Aff, Bf)

        # obtaine PETSc solf
        xf = solf.x.petsc_vec
        dxf = ds.x.petsc_vec

        # initialize twoscale loop by setting solf using standard part of the coarse enriched
        # field guess given by the user in enriched_field
        cm.projectStdCoarse(enriched_field, solf)

        # compute initial relative residual : |res|/|b|
        nb = BDf.norm()
        ra = residual(ADff, BDf, xf, 1.0)
        hrb = [ra / nb]
        # compute initial relative residual : |res|/|res0|
        nr = ra
        hrr = [1.0]
        # compute initial relative variation : |du|/|u0|
        nd = np.sqrt(xf.dot(xf))
        rds = 1.0
        hds = [rds]
        ds.x.array[:] = -solf.x.array
        # use max
        nm = max(nb, nr)
        epsr = nm * eps

        master = enriched_field.function_space.mesh.comm.rank == 0

        if do_mpc:
            solf.x.scatter_forward()
            mpc.backsubstitution(solf)
        warped = util.root_field(solf, scale)
        if do_mpc:
            mpc.homogenize(solf)
        if master:
            if patch:
                plt = pv.Plotter(shape=(1, 3))
            else:
                plt = pv.Plotter(shape=(1, 2))
            plt.open_gif(filename, fps=1)
            plt.subplot(0, 1)
            chart = pv.Chart2D()
            chart.line(range(len(hrb)), hrb, label="|res|/|b|")
            chart.scatter(range(len(hrb)), hrb)
            chart.line(range(len(hrr)), hrr, color="#F5B027", label="|res|/|res_0|")
            chart.scatter(range(len(hrr)), hrr, color="#F5B027")
            chart.line(range(len(hds)), hds, color="#D41E0F", label="|ds|/|s|")
            chart.scatter(range(len(hds)), hds, color="#D41E0F")
            chart.x_label = "iterations"
            chart.y_label = "Relative residual"
            plt.add_chart(chart)
            plt.subplot(0, 0)
            plt.add_mesh(warped, show_edges=True, show_scalar_bar=True)
            plt.add_title("iter 0: {}".format(ra / nm), font_size=8)
            if camera is not None:
                plt.camera_position = camera
            if patch:
                plt.subplot(0, 2)
            else:
                plt.write_frame()
        if patch:
            pm.solveProblems(solf)
            for seq in list_seq:
                idp = pm.grabPatchSolution(seq, patch_field)
                patch_field.x.scatter_forward()
                if do_mpc:
                    mpc.backsubstitution(patch_field)
                # childs cells of the support of enriched nodes
                if idp > -1:
                    cells = []
                    for el in adj.links(idp):
                        cells.append(sj.getChildren(el))
                    cells = np.sort(np.concatenate(cells))
                else:
                    cells = np.empty(0, dtype=int)
                # submesh of the support
                sdom = mesh.create_submesh(domain, dim, cells)
                space_patch = functionspace(
                    sdom[0], sdom[0].ufl_domain().ufl_coordinate_element()
                )
                field_patch = Function(space_patch)
                cell_over = np.arange(
                    sdom[0].topology.index_map(dim).size_local, dtype=int
                )
                link = create_interpolation_data(space_patch, fine_space, cell_over)
                field_patch.interpolate_nonmatching(patch_field, cell_over, link)
                warpedf = util.root_field(field_patch, scale)
                if master:
                    plt.add_mesh(warpedf, show_edges=True, show_scalar_bar=True)
            if master:
                if camera is not None:
                    plt.camera_position = camera
                plt.write_frame()

        # enter the loop
        i = 0
        stage1 = PETSc.Log.Stage("solvePMV")
        stage2 = PETSc.Log.Stage("resetCMV")
        stage3 = PETSc.Log.Stage("PEupdateCMV")
        stage4 = PETSc.Log.Stage("updateCMV")
        stage5 = PETSc.Log.Stage("solveCMV")
        stage6 = PETSc.Log.Stage("residualV")
        if master:
            print(f"At twoscale iteration {i} residual is {ra / nb}(b) 1.(r) 1.(ds)")
        while i < itmx and ra > epsr and rds > eps / 100:
            stage1.push()
            pm.solveProblems(solf)
            stage1.pop()
            stage2.push()
            cm.resetCoarseToStd()
            stage2.pop()
            stage3.push()
            cm.updateEnrichedOperator(pm, efunc)
            stage3.pop()
            stage4.push()
            cm.updateEnrichCoarse(Aff, Bf)
            stage4.pop()
            stage5.push()
            cm.solve(solf)
            stage5.pop()
            stage6.push()
            ra = residual(ADff, BDf, xf, 1.0)
            stage6.pop()
            ds.x.array[:] += solf.x.array
            rds = np.sqrt(dxf.dot(dxf)) / nd
            hrb.append(ra / nb)
            hrr.append(ra / nr)
            hds.append(rds)
            ds.x.array[:] = -solf.x.array
            i = i + 1
            if do_mpc and True:
                solf.x.scatter_forward()
                mpc.backsubstitution(solf)
            warped = util.root_field(solf, scale)
            if do_mpc and True:
                mpc.homogenize(solf)
            if master:
                print(
                    f"At twoscale iteration {i} residual is {ra / nb}(b) {ra / nr}(r) {rds}(ds)"
                )
                plt.clear()
                plt.subplot(0, 1)
                chart = pv.Chart2D()
                chart.line(range(len(hrb)), hrb, label="|res|/|b|")
                chart.scatter(range(len(hrb)), hrb)
                chart.line(range(len(hrr)), hrr, color="#F5B027", label="|res|/|res_0|")
                chart.scatter(range(len(hrr)), hrr, color="#F5B027")
                chart.line(range(len(hds)), hds, color="#D41E0F", label="|ds|/|s|")
                chart.scatter(range(len(hds)), hds, color="#D41E0F")
                chart.x_label = "iterations"
                chart.y_label = "Criterion"
                chart.y_axis.log_scale = True
                plt.add_chart(chart)
                plt.subplot(0, 0)
                plt.add_mesh(warped, show_edges=True, show_scalar_bar=True)
                plt.add_title("iter {}: {}".format(i, ra / nm), font_size=8)
                if camera is not None:
                    plt.camera_position = camera
                if patch:
                    plt.subplot(0, 2)
                else:
                    plt.write_frame()
            if patch:
                for seq in list_seq:
                    idp = pm.grabPatchSolution(seq, patch_field)
                    patch_field.x.scatter_forward()
                    if do_mpc:
                        mpc.backsubstitution(patch_field)
                    # childs cells of the support of enriched nodes
                    if idp > -1:
                        cells = []
                        for el in adj.links(idp):
                            cells.append(sj.getChildren(el))
                        cells = np.sort(np.concatenate(cells))
                    else:
                        cells = np.empty(0, dtype=int)
                    # submesh of the support
                    sdom = mesh.create_submesh(domain, dim, cells)
                    space_patch = functionspace(
                        sdom[0], sdom[0].ufl_domain().ufl_coordinate_element()
                    )
                    field_patch = Function(space_patch)
                    cell_over = np.arange(
                        sdom[0].topology.index_map(dim).size_local, dtype=int
                    )
                    link = create_interpolation_data(space_patch, fine_space, cell_over)
                    field_patch.interpolate_nonmatching(patch_field, cell_over, link)
                    warpedf = util.root_field(field_patch, scale)
                    if master:
                        plt.add_mesh(warpedf, show_edges=True, show_scalar_bar=True)
                if master:
                    if camera is not None:
                        plt.camera_position = camera
                    plt.write_frame()

        if master:
            plt.close()
        if do_mpc:
            # xf.view()
            solf.x.scatter_forward()
            mpc.backsubstitution(solf)
            # xf.view()

        return solf, ra / nm, i, pm, cm, hrb, hrr, hds

    # =================================================================
    def initLinearBasicLoop(
        sj: core.scaleJump,
        A: PETSc.Mat,
        B: PETSc.Vec,
        fine_space: FunctionSpace,
        enriched_field: Function,
        mpc: typing.Optional[MultiPointConstraint] = None,
        bc: list[DirichletBC] = [],
    ):
        """

        Function to initialize twoscale object used in runLinearBasicLoop

        :param sj: The scale jump describing the two scale
        :param A: The fine scale assembled matrix (it can be either with Dirichlet boundary condition eliminated or not)
        :param B: The fine scale assembled rhs (it can be either with Dirichlet boundary condition eliminated or not)
        :param fine_space: The space describing fine scale discretization related to fine scale linear problem
        :param enriched_field: The field describing enriched field at coarse scale. The associate linear problem
             is managed by coarseManager object
        :type enriched_field: `Function <https://docs.fenicsproject.org/dolfinx/v0.9.0/python/generated/dolfinx.fem.html#dolfinx.fem.Function>`_
        :param mpc: The multi point constraint, if any, used to create fine_space and created from a call to core.generateMPC with sj.
        :type mpc: `MultiPointConstraint <https://jsdokken.com/dolfinx_mpc/docs/api.html#dolfinx_mpc.MultiPointConstraint>`_ or None

        :return: The field describing fine scale function related to fine scale resolution by the twoScale solver,
                             the coarseManager object to use for the resolution
                             and the patchManager object to use for the resolution
        :rtype: tuple Function,coarseManager,patchManager

        :warning: A and B must be both with Dirichlet boundary condition eliminated or not. Mixing eliminated and not eliminated is an error

        """

        # check coherance with mpc
        do_mpc = sj.needs_mpc
        if do_mpc and mpc is None:
            raise RuntimeError(
                "scale jump provided expect mpc creation and you provide no mpc !"
            )

        # solution field at fine scale
        if do_mpc:
            solf = Function(mpc.function_space, name="sol_fine_ts")
        else:
            solf = Function(fine_space, name="sol_fine_ts")

        # generate coarseManager to deal with enriched problem at coarse scale
        cm = core.generateCoarseManager(
            sj, fine_space, enriched_field.function_space, mpc, bc
        )
        # generate patchManager to deal with patches problem at fine scale
        pm = core.generatePatchManager(sj, fine_space)

        # generate patches problem from fine linear assembled system with Dirichlet BC eliminated
        pm.generateProblems(A, B)

        return solf, cm, pm

    # =================================================================
    def runLinearBasicLoop(
        solf: Function,
        cm: core.coarseManager,
        pm: core.patchManager,
        Aff: PETSc.Mat,
        ADff: PETSc.Mat,
        Bf: PETSc.Vec,
        BDf: PETSc.Vec,
        efunc: core.enrichedFunction,
        enriched_field: Function,
        mpc: typing.Optional[MultiPointConstraint] = None,
        itmx=10,
        eps=1.0e-3,
        reset_sol=True,
    ):
        """
        Function to solve a linear problem by looping in between scale with the twoscale approach


        :param solf: The field describing fine scale function related to fine scale resolution by the twoScale solver
        :param cm: coarseManager object initialized by initLinearBasicLoop function
        :type cm: twoscale.core.coarseManager object
        :param pm: patchManager object initialized by initLinearBasicLoop function
        :type pm: twoscale.core.patchManager object
        :param Aff: The fine scale assembled matrix
        :param ADff: The fine scale assembled matrix with fine Dirichlet boundary condition eliminated
        :param Bf: The fine scale assembled rhs
        :param BDf: The fine scale assembled rhs with fine Dirichlet boundary condition eliminated treated
        :param efunc: The enriched function functor that transform patch solution into a enriched
             function (i.g. shifting field to force enriched dof to be null)
        :param enriched_field: The field describing enriched field at coarse scale. The associate linear problem
             is managed by coarseManager object
        :type enriched_field: `Function <https://docs.fenicsproject.org/dolfinx/v0.9.0/python/generated/dolfinx.fem.html#dolfinx.fem.Function>`_
        :param mpc: The multi point constraint, if any, used to create fine_space and created from a call to core.generateMPC with sj.
        :type mpc: `MultiPointConstraint <https://jsdokken.com/dolfinx_mpc/docs/api.html#dolfinx_mpc.MultiPointConstraint>`_ or None
        :param itmx: The maximum number of iteration to compute
        :type itmx: int
        :param eps: The target precision for  relative residual value to be considered as null
        :type eps: floating point value
        :param reset_sol: Reset the solution field using enrichied_fied by projection with standard operator

        :return:  the last min residual computed and the number of iteration done in the loop
        :rtype: tuple float,int

        """

        # generate standard part of the coarse enriched problem from fine linear assembled system
        cm.setStdCoarse(Aff, Bf)

        # obtaine PETSc solf
        xf = solf.x.petsc_vec

        if reset_sol:
            # initialize twoscale loop by setting solf using standard part of the coarse enriched
            # field guess given by the user in enriched_field
            cm.projectStdCoarse(enriched_field, solf)

        # compute initial relative residual : |res|/|b|
        nb = BDf.norm()
        ra = residual(ADff, BDf, xf, 1.0)
        hrb = [ra / nb]
        # compute initial relative residual : |res|/|res0|
        nr = ra
        hrr = [1.0]
        # use max
        nm = max(nb, nr)
        epsr = nm * eps

        # enter the loop
        i = 0
        while i < itmx and ra > epsr:
            pm.solveProblems(solf)
            cm.resetCoarseToStd()
            cm.updateEnrichedOperator(pm, efunc)
            cm.updateEnrichCoarse(Aff, Bf)
            cm.solve(solf)
            ra = residual(ADff, BDf, xf, 1.0)
            hrb.append(ra / nb)
            hrr.append(ra / nr)
            i = i + 1

        if mpc is not None:
            solf.x.scatter_forward()
            mpc.backsubstitution(solf)

        return ra / nm, i, hrb, hrr

    # =================================================================
    def runLinearBasicLoopEImp(
        solf: Function,
        cm: core.coarseManager,
        pm: core.patchManager,
        Aff: PETSc.Mat,
        ADff: PETSc.Mat,
        Bf: PETSc.Vec,
        BDf: PETSc.Vec,
        efunc: core.enrichedFunction,
        enriched_field: Function,
        mpc: typing.Optional[MultiPointConstraint] = None,
        itswitch=4,
        itmx=10,
        eps=1.0e-3,
        reset_sol=True,
    ):
        """
         Function to solve a linear problem by looping in between scale with the twoscale approach
         At a specific iteration the enriched dofs are all set to 1 considering that enrichment functions
         are sufficiently representative of the phenomena so that enriched dof fluctuation can be ignored
         at coarse level.

        :note: This function can only be used when enrichment function is shifted because its only in this case
        that enriched dofs converge to one.


         :param solf: The field describing fine scale function related to fine scale resolution by the twoScale solver
         :param cm: coarseManager object initialized by initLinearBasicLoop function
         :type cm: twoscale.core.coarseManager object
         :param pm: patchManager object initialized by initLinearBasicLoop function
         :type pm: twoscale.core.patchManager object
         :param Aff: The fine scale assembled matrix
         :param ADff: The fine scale assembled matrix with fine Dirichlet boundary condition eliminated
         :param Bf: The fine scale assembled rhs
         :param BDf: The fine scale assembled rhs with fine Dirichlet boundary condition eliminated treated
         :param efunc: The enriched function functor that transform patch solution into a enriched
              function (i.g. shifting field to force enriched dof to be null)
         :param enriched_field: The field describing enriched field at coarse scale. The associate linear problem
              is managed by coarseManager object
         :type enriched_field: `Function <https://docs.fenicsproject.org/dolfinx/v0.9.0/python/generated/dolfinx.fem.html#dolfinx.fem.Function>`_
         :param mpc: The multi point constraint, if any, used to create fine_space and created from a call to core.generateMPC with sj.
         :type mpc: `MultiPointConstraint <https://jsdokken.com/dolfinx_mpc/docs/api.html#dolfinx_mpc.MultiPointConstraint>`_ or None
         :param itswitch: The maximum number of iteration to compute without imposing enriched dofs to one
         :type itswitch: int
         :param itmx: The maximum number of iteration to compute
         :type itmx: int
         :param eps: The target precision for  relative residual value to be considered as null
         :type eps: floating point value
         :param reset_sol: Reset the solution field using enrichied_fied by projection with standard operator

         :return:  the last min residual computed and the number of iteration done in the loop
         :rtype: tuple float,int

        """

        # generate standard part of the coarse enriched problem from fine linear assembled system
        # and generate also information for imposed enriched dofs operations
        cm.setStdCoarse(Aff, Bf, True)

        # obtaine PETSc solf
        xf = solf.x.petsc_vec

        if reset_sol:
            # initialize twoscale loop by setting solf using standard part of the coarse enriched
            # field guess given by the user in enriched_field
            cm.projectStdCoarse(enriched_field, solf)

        # compute initial relative residual : |res|/|b|
        nb = BDf.norm()
        ra = residual(ADff, BDf, xf, 1.0)
        hrb = [ra / nb]
        # compute initial relative residual : |res|/|res0|
        nr = ra
        hrr = [1.0]
        # use max
        nm = max(nb, nr)
        epsr = nm * eps

        # enter the loop
        i = 0
        while i < itmx and ra > epsr:
            pm.solveProblems(solf)
            cm.resetCoarseToStd()
            cm.updateEnrichedOperator(pm, efunc)
            if i > itswitch:
                cm.updateEImp()
                cm.solveEImp(solf)
            else:
                cm.updateEnrichCoarse(Aff, Bf)
                cm.solve(solf)
            ra = residual(ADff, BDf, xf, 1.0)
            hrb.append(ra / nb)
            hrr.append(ra / nr)
            i = i + 1

        if mpc is not None:
            solf.x.scatter_forward()
            mpc.backsubstitution(solf)

        return ra / nm, i, hrb, hrr
