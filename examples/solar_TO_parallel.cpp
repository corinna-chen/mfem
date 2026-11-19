/* 
 ---------------- PSEUDOCODE ----------------

// ============ PARAMETERS ============
//from ex37

// TO DO: Update these once parameters are figured out
ref_levels = 5; 
order = 2; 
alpha = 1; 
growth = 2; 
epsilon = 0.01;
max_it = 1e3;
itol = 1e-2;
ntol = 1e-4;

//from Gupta papers
p = 3; // shading penalization
J_L = 353;  //photocurrent density [A/m^2]
J_0 = 0.0029; //reverse bias density [A/m^2]
V_mp = 0.49;  // operating voltage [V] - estimate from jv curve
thickness_tco = 200; //thickness [nm]
thickness_metal = 10; //thickness [um]
sigma_tco = 5e5; //conductivity (ITO) [S/m] - research
sigma_metal = 6.3e7; //conductivity (silver) [S/m]
q //conductivity interpolation exponent, will have to decide
psi0 = inv_sigmoid(rho_init) // uniform start, e.g. rho_init = 0.1


// ============ 1. MESH + BCs ============
//gets is us the mesh and left side bus bar (similar to ex37)
Mesh mesh = 0.156 * 0.156; solar cell domain [m^2]
for each boundary element:
    if midpoint is on the busbar:  attribute = 1
    else:                          attribute = 2
mesh.SetAttributes()
refine ref_levels times

// ============ 2. FE SPACES ============
state_fec   = H1(order, dim)                 // V  (scalar -> NO vdim)
filter_fec  = H1(order, dim)                 // rho_tilde, w_tilde
control_fec = L2(order-1, dim, GaussLobatto) // psi
state_fes, filter_fes, control_fes

// ============ 3. GRIDFUNCTIONS ============
V, rho_filter, w_filter, grad, psi, psi_old
V = 0;  psi = psi0;  psi_old = psi0
rho = MappedGridFunctionCoefficient(psi, sigmoid)

// ============ 4. PHYSICS SOLVER (DiffusionSolver) ============
ess_bdr = [1, 0]            // attribute 1 (busbar): V = 0
                            // attribute 2: Neumann (default)
PhysSolver.SetMesh / SetOrder / SetEssentialBoundary(ess_bdr)
// diffusion coeff + RHS are set INSIDE the loop (they depend on rho_tilde)

// ============ 5. FILTER SOLVER + M ============
same as ex37 (FilterSolver, AssembleDiffusionBilinear once, M = inverse mass on L2)

// ============ 6. LOOP ============
for k = 1..max_it:
    if alpha = (k == 1) then alpha0 else k^growth

    // Step 1: filter
    FilterSolver.RHS = rho ;  solve ;  rho_filter = solution

    // Step 2: state (voltage)
    sigma_cf  = sigma_tco + (sigma_metal - sigma_tco) * rho_filter^q
    source_cf = J_L * (1 - rho_filter)^p
    PhysSolver.DiffusionCoeff = sigma_cf
    PhysSolver.RHS            = source_cf
    (re-assemble) ;  solve ;  V = solution

    // Step 3: adjoint filter
    //   adjoint of the physics is just 2V (problem is self-adjoint)
    //   pointwise sensitivity wrt rho_tilde:
    dJ_cf = -sigma'(rho_filter) * |grad V|^2
            + p*J_L*(1-rho_filter)^(p-1) * (V_mp - 2V)
    FilterSolver.RHS = dJ_cf ;  solve ;  w_filter = solution

    // Step 4: gradient (L2 projection)
    w_rhs = LinearForm(control_fes, DomainLFIntegrator(w_filter))
    grad  = M * w_rhs

    // Step 5: update (no volume projection)
    psi += -alpha * grad

    // stopping test: same as ex37
    norm_increment = L1 norm of (rho - rho_old)
    norm_reduced_grad = norm_increment / alpha
    psi_old = psi

    // print: resistive loss, shading loss, total J
    if (norm_reduced_grad < ntol and norm_increment < itol) break

    */

/* ------------- NOTES -------------
    Things that need to be fixed: 
    1. play around with the parameters
    2. how do i get the diagram to be more solar cell like
    3. refine mesh before boundary conditions
*/

#include "mfem.hpp"
#include <iostream>
#include <fstream>
#include "ex37.hpp"
 
using namespace std;
using namespace mfem;


class MetallizationSensitivityCoefficient : public Coefficient
{
protected:
   GridFunction *rho_filter, *V;
   real_t sig_metal_sheet, q, p, J_L, V_mp, scale;
   Vector gradV;
public:
   MetallizationSensitivityCoefficient(GridFunction *rho_filter_, GridFunction *V_,
                                       real_t sig_metal_sheet_, real_t q_, real_t p_,
                                       real_t J_L_, real_t V_mp_, real_t scale_)
      : rho_filter(rho_filter_), V(V_), sig_metal_sheet(sig_metal_sheet_),
        q(q_), p(p_), J_L(J_L_), V_mp(V_mp_), scale(scale_) { }

   real_t Eval(ElementTransformation &T, const IntegrationPoint &ip) override
   {
      T.SetIntPoint(&ip);
      real_t rt = std::min(std::max(rho_filter->GetValue(T, ip), real_t(0.0)),
                           real_t(1.0));               // clamp filter overshoot
      real_t v  = V->GetValue(T, ip);
      V->GetGradient(T, gradV);

      real_t dsigma = q * pow(rt, q - 1.0) * sig_metal_sheet;
      real_t val = -dsigma * (gradV * gradV)
                   + p * J_L * pow(1.0 - rt, p - 1.0) * (V_mp - 2.0 * v);
      return val / scale;
   }
};

int main(int argc, char *argv[])
{
   // 0. Initialize MPI and HYPRE.
   Mpi::Init();
   int num_procs = Mpi::WorldSize();
   int myid = Mpi::WorldRank();
   Hypre::Init();

   // 1. Parse command-line options.

   int ref_levels = 8; //10 for the element size to be 0.1mm  or have wider busbar and ε
   int order = 2;
   real_t alpha = 0.01; //could also do 0.01? for more agressive converge? should we remove bc of backtracking line search

   // Backtracking line search (adaptive alpha_k)
   real_t armijo_c = 1e-4;   // sufficient decrease constant
   real_t bt_shrink = 0.5;   // alpha <- bt_shrink * alpha on a rejected step
   real_t alpha_grow = 1.5;  // alpha <- alpha_grow * alpha after a step accepted with no backtracking
   int bt_max = 20;          // max backtracks per iteration

   // real_t growth = 0;
   real_t epsilon = 0.0006; //10mm - kind of large, smallest epsilon for ref_level 5 is 0.005 (6:0.0025, 7:0.0012)
   int max_it = 1e3;
   real_t itol = 1e-6;
   real_t ntol = 1e-4;
   real_t J_L = 353; //photocurrent density [A/m^2]
   real_t J_0 = 0.0029; //reverse bias density [A/m^2]
   real_t V_mp = 0.49; // operating voltage [V] - estimate from jv curve
   real_t t_tco = 200e-9; //thickness [m]
   real_t t_metal = 10e-6; //thickness [m]
   real_t sigma_tco = 5e5; //conductivity (ITO) [S/m] - research
   real_t sigma_metal = 6.3e7; //conductivity (silver) [S/m]
   // conductivity interpolation exponent, will have to decide.
   // σ(ρ̃) = (TCO part) + ρ̃^q × (metal part). - need to decide on a p and q
   real_t p = 3; // shading penalization
   real_t q = 3; // conductance penalization
   real_t rho_init = 0.2; //Initial guess for metal density on the grid
   real_t psi0 = inv_sigmoid(rho_init); // latent variable start value
   real_t cell_size = 0.156; // side length of a stnd square solar cell [m]
   real_t busbar_width = 0.001; //busbar length along the left edge of the cell [m]

   bool glvis_visualization = true;
   bool paraview_output = false;
 
   OptionsParser args(argc, argv);
   args.AddOption(&ref_levels, "-r", "--refine",
                  "Number of times to refine the mesh uniformly.");
   args.AddOption(&order, "-o", "--order",
                  "Order (degree) of the finite elements.");
   args.AddOption(&alpha, "-alpha", "--alpha-step-length",
                  "Step length for gradient descent.");
   args.AddOption(&armijo_c, "-armijo", "--armijo-c",
                  "Armijo sufficient decrease constant.");
   args.AddOption(&bt_shrink, "-bt-shrink", "--backtrack-shrink",
                  "Step length shrink factor on a rejected step.");
   args.AddOption(&alpha_grow, "-alpha-grow", "--alpha-grow",
                  "Step length growth factor after an accepted step with no backtracking.");
   args.AddOption(&bt_max, "-bt-max", "--backtrack-max",
                  "Maximum number of backtracks per iteration.");

   // args.AddOption(&growth, "-growth", "--alpha-growth-rate",
   //                "Growth rate of step length for gradient descent.");
   args.AddOption(&epsilon, "-epsilon", "--epsilon-thickness",
                  "Length scale for ρ.");
   args.AddOption(&max_it, "-mi", "--max-it",
                  "Maximum number of gradient descent iterations.");
   args.AddOption(&itol, "-itol", "--abs-tol",
                  "Increment exit tolerance.");
   args.AddOption(&ntol, "-ntol", "--rel-tol",
                  "Normalized exit tolerance.");
   //My args
   args.AddOption(&p, "-p", "--p",
                  "Shading penalization p.");
   args.AddOption(&J_L, "-J_L", "--J_L",
                  "Photocurrent density [A/m^2] J_L.");
   args.AddOption(&J_0, "-J_0", "--J_0",
                  "Reverse bias density [A/m^2] J_0.");
   args.AddOption(&V_mp, "-V_mp", "--V_mp",
                  "Operating voltage [V]. V_mp");
   args.AddOption(&t_tco, "-t_tco", "--t_tco",
                  "Thickness of TCO [m] t_tco.");
   args.AddOption(&t_metal, "-t_metal", "--t_metal",
                  "Thickness of metal [m] t_metal.");
   args.AddOption(&sigma_tco, "-sigma_tco", "--sigma_tco",
                  "Conductivity of TCO material. sigma_tco");
   args.AddOption(&sigma_metal, "-sigma_metal", "--sigma_metal",
                  "Conductivity of metal material. sigma_metal");
   args.AddOption(&q, "-q", "--q",
                  "Conductivity interpolation exponent. q");
   args.AddOption(&cell_size, "-cell_size", "--cell_size",
                  "Side length for solar cell. cell_size");
   args.AddOption(&busbar_width, "-busbar_width", "--busbar_width",
                  "Busbar length along the left edge. busbar_width");
   args.AddOption(&rho_init, "-rho_init", "--rho_init",
                  "Initial guess for metal density. rho_init");
   args.AddOption(&glvis_visualization, "-vis", "--visualization", "-no-vis",
                  "--no-visualization",
                  "Enable or disable GLVis visualization.");
   args.AddOption(&paraview_output, "-pv", "--paraview", "-no-pv",
                  "--no-paraview",
                  "Enable or disable ParaView output.");
   args.Parse();
   if (!args.Good())
   {
      if (myid == 0)
      {
         args.PrintUsage(mfem::out);
      }
      MPI_Finalize();
      return 1;
   }
   if (myid == 0)
   {
      mfem::out << num_procs << " processes created.\n";
      args.PrintOptions(mfem::out);
   }
   epsilon *= cell_size;

   // Serial mesh first (the ParMesh gets built from it after the BCs are set)
   Mesh mesh = Mesh::MakeCartesian2D(1, 1, mfem::Element::Type::QUADRILATERAL,
                                     true, cell_size, cell_size);
   int dim = mesh.Dimension();

   // 2. Refine the Mesh
   for (int lev = 0; lev < ref_levels; lev++)
   {
      mesh.UniformRefinement();
   }

   // 3. Set BCs (on the SERIAL mesh, before making the ParMesh).
   for (int i = 0; i < mesh.GetNBE(); i++)
   {
      Element * be = mesh.GetBdrElement(i);
      Array<int> vertices;
      be->GetVertices(vertices);

      real_t * coords1 = mesh.GetVertex(vertices[0]);
      real_t * coords2 = mesh.GetVertex(vertices[1]);

      Vector center(2);
      center(0) = 0.5*(coords1[0] + coords2[0]);
      center(1) = 0.5*(coords1[1] + coords2[1]);

      //To have a shorter busbar segement - ignore for now
      //if (abs(center(0) - 0.0) < 1e-10 && abs(center(1) - 0.5*cell_size) < 0.5*busbar_width)
      //wo short contacts at the left-edge corners.
      if (abs(center(0) - 0.0) < 1e-10)
      {
         real_t half_cell_size = cell_size/2;
         if (abs(abs(center(1)-half_cell_size)-half_cell_size) < 0.05*cell_size)
         {
         // the left edge
         be->SetAttribute(1);
         }
      }
      else
      {
         // all other boundaries
         be->SetAttribute(2);
      }
   }
   mesh.SetAttributes();

   // Make the parallel mesh, then clear the serial one.
   // From here on, ONLY use pmesh.
   ParMesh pmesh(MPI_COMM_WORLD, mesh);
   mesh.Clear();

   // 4. Define the necessary finite element spaces on the mesh.
   H1_FECollection state_fec(order, dim); // space for V
   H1_FECollection filter_fec(order, dim); // space for ρ̃
   L2_FECollection control_fec(order-1, dim,
                               BasisType::GaussLobatto); // space for ψ
   ParFiniteElementSpace state_fes(&pmesh, &state_fec);
   ParFiniteElementSpace filter_fes(&pmesh, &filter_fec);
   ParFiniteElementSpace control_fes(&pmesh, &control_fec);

   HYPRE_BigInt state_size = state_fes.GlobalTrueVSize();
   HYPRE_BigInt control_size = control_fes.GlobalTrueVSize();
   HYPRE_BigInt filter_size = filter_fes.GlobalTrueVSize();
   if (myid == 0)
   {
      mfem::out << "Number of state unknowns: " << state_size << std::endl;
      mfem::out << "Number of filter unknowns: " << filter_size << std::endl;
      mfem::out << "Number of control unknowns: " << control_size << std::endl;
   }

   // 5. Set the initial guess for ρ.
   ParGridFunction V(&state_fes);
   ParGridFunction psi(&control_fes);
   ParGridFunction psi_old(&control_fes);
   ParGridFunction rho_filter(&filter_fes);
   V = 0.0;
   rho_filter = rho_init;
   psi = inv_sigmoid(rho_init);
   psi_old = inv_sigmoid(rho_init);

   // ρ = sigmoid(ψ)
   MappedGridFunctionCoefficient rho(&psi, sigmoid);
   // Interpolation of ρ = sigmoid(ψ) in control fes (for ParaView output)
   ParGridFunction rho_gf(&control_fes);
   // ρ - ρ_old = sigmoid(ψ) - sigmoid(ψ_old)
   DiffMappedGridFunctionCoefficient succ_diff_rho(&psi, &psi_old, sigmoid);

   // 6. Set-up the physics solver.
   int maxat = pmesh.bdr_attributes.Max();
   Array<int> ess_bdr(maxat);
   ess_bdr = 0;
   ess_bdr[0] = 1;
   ConstantCoefficient one(1.0);

   // Sheet conductances [S] = conductivity * thickness
   const real_t sigma_tco_sheet = sigma_tco * t_tco;
   const real_t sigma_metal_sheet = sigma_metal * t_metal;

   //sigma(ρ̃) = sigma_tco_sheet + ρ̃^q * sigma_metal_sheet
   // SIMPInterpolationCoefficient sigma_cf(&rho_filter, sigma_tco_sheet,
   //                                       sigma_tco_sheet + sigma_metal_sheet, q);
   // MappedGridFunctionCoefficient source_cf(&rho_filter, [=](real_t x)
   // {
   //    return J_L * pow(1.0 - x, p);
   // });

   // added this after impossible cell was generated
      MappedGridFunctionCoefficient sigma_cf(&rho_filter, [=](real_t x)
   {
      real_t c = std::min(std::max(x, real_t(0.0)), real_t(1.0));
      return sigma_tco_sheet + pow(c, q) * sigma_metal_sheet;
   });
   MappedGridFunctionCoefficient source_cf(&rho_filter, [=](real_t x)
   {
      real_t c = std::min(std::max(x, real_t(0.0)), real_t(1.0));
      return J_L * pow(1.0 - c, p);
   });

   DiffusionSolver * VoltageSolver = new DiffusionSolver();
   VoltageSolver->SetMesh(&pmesh);
   VoltageSolver->SetOrder(state_fec.GetOrder());
   VoltageSolver->SetDiffusionCoefficient(&sigma_cf);
   VoltageSolver->SetRHSCoefficient(&source_cf);
   VoltageSolver->SetEssentialBoundary(ess_bdr);
   VoltageSolver->SetupFEM();

   // 7. Set-up the filter solver.
   ConstantCoefficient eps2_cf(epsilon*epsilon);
   DiffusionSolver * FilterSolver = new DiffusionSolver();
   FilterSolver->SetMesh(&pmesh);
   FilterSolver->SetOrder(filter_fec.GetOrder());
   FilterSolver->SetDiffusionCoefficient(&eps2_cf);
   FilterSolver->SetMassCoefficient(&one);
   Array<int> ess_bdr_filter;
   if (pmesh.bdr_attributes.Size())
   {
      ess_bdr_filter.SetSize(pmesh.bdr_attributes.Max());
      ess_bdr_filter = 0;
   }
   FilterSolver->SetEssentialBoundary(ess_bdr_filter);
   FilterSolver->SetupFEM();
   FilterSolver->AssembleDiffusionBilinear();

   ParBilinearForm mass(&control_fes);
   mass.AddDomainIntegrator(new InverseIntegrator(new MassIntegrator(one)));
   mass.Assemble();
   HypreParMatrix M;
   Array<int> empty;
   mass.FormSystemMatrix(empty, M);

   // 8. Define the Lagrange multiplier and gradient functions.
   ParGridFunction grad(&control_fes);
   ParGridFunction w_filter(&filter_fes);
   // ParGridFunction grad_old(&control_fes);
   // ParGridFunction rho_old_gf(&control_fes);
   // grad_old = 0.0;

   // 9. Define some tools for later.
   ParGridFunction onegf(&control_fes);
   onegf = 1.0;
   ParGridFunction zerogf(&control_fes);
   zerogf = 0.0;
   ParLinearForm vol_form(&control_fes);
   vol_form.AddDomainIntegrator(new DomainLFIntegrator(one));
   vol_form.Assemble();
   real_t domain_area = vol_form(onegf);

   // 10. Connect to GLVis. Prepare for ParaView output.
   char vishost[] = "localhost";
   int visport = 19916;
   socketstream sout_r;
   if (glvis_visualization)
   {
      sout_r.open(vishost, visport);
      sout_r.precision(8);
   }

   mfem::ParaViewDataCollection paraview_dc("metallization", &pmesh);
   if (paraview_output)
   {
      rho_gf.ProjectCoefficient(rho);
      paraview_dc.SetPrefixPath("ParaView");
      paraview_dc.SetLevelsOfDetail(order);
      paraview_dc.SetDataFormat(VTKFormat::BINARY);
      paraview_dc.SetHighOrderOutput(true);
      paraview_dc.SetCycle(0);
      paraview_dc.SetTime(0.0);
      paraview_dc.RegisterField("voltage", &V);
      paraview_dc.RegisterField("density", &rho_gf);
      paraview_dc.RegisterField("filtered_density", &rho_filter);
      paraview_dc.Save();
   }

   // 11. Iterate:

   // Storage for the Barzilai-Borwein step (previous iterate's psi, rho, gradient)
   ParGridFunction psi_prev(&control_fes), rho_prev(&control_fes), grad_prev(&control_fes);
   ParGridFunction diff_psi(&control_fes), diff_rho(&control_fes), diff_grad(&control_fes);
   const real_t alpha_min = 1e-8, alpha_max = 1e3; // tune these

   for (int k = 1; k <= max_it; k++)
   {
      // Save previous rho and gradient for adaptive alpha
       rho_gf.ProjectCoefficient(rho);
      // rho_old_gf = rho_gf;

      // // Save previous gradient
      // if (k > 1)
      // {
      //    grad_old = grad;
      // }

      // alpha = alpha0 * std::pow((real_t) k, growth);
      if (myid == 0)
      {
         mfem::out << "\n Step = " << k << std::endl;
      }

      // Step 1 - Filter Solve
      FilterSolver->SetRHSCoefficient(&rho);
      FilterSolver->Solve();
      rho_filter = *FilterSolver->GetFEMSolution();

      // Step 2 - State Solve: -div(sigma(rho~) grad V) = J_L (1-rho~)^p
      VoltageSolver->AssembleDiffusionBilinear();   // sigma changed, rebuild matrix
      VoltageSolver->Solve();
      V = *VoltageSolver->GetFEMSolution();


      // Step 3 - Adjoint filter solve
      const real_t J_scale = V_mp * J_L;
      MappedGridFunctionCoefficient shade_cf(&rho_filter, [=](real_t x)
      {
         real_t c = std::min(std::max(x, real_t(0.0)), real_t(1.0));
         return V_mp * J_L * (1.0 - pow(1.0 - c, p));
      });
      
      MetallizationSensitivityCoefficient rhs_cf(&rho_filter, &V, sigma_metal_sheet,
                                                 q, p, J_L, V_mp, J_scale);
      FilterSolver->SetRHSCoefficient(&rhs_cf);
      FilterSolver->Solve();
      w_filter = *FilterSolver->GetFEMSolution();

      // Step 4 - Compute gradient
      // ψ → ρ → ρ̃ → V (state) → J is the order - back prop does this backwards
      GridFunctionCoefficient w_cf(&w_filter);
      ParLinearForm w_rhs(&control_fes);
      w_rhs.AddDomainIntegrator(new DomainLFIntegrator(w_cf));
      w_rhs.Assemble();
      M.Mult(w_rhs, grad);

      // BB initial step for the line search (replaces alpha_grow).
      // i believe i added this part here
      // alpha_trial = abs(<rho - rho_old, psi - psi_old> / <rho - rho_old, df - df_old>);
      // alpha_trial = abs(InnerProduct(comm, diff_rho, diff_psi) / InnerProduct(diff_rho, diff_w));

      // alpha = | (drho, dpsi) / (drho, dgrad) |, using the change since the last iteration.
      // k == 1 has no previous iterate, so it just uses -alpha.
      rho_gf.ProjectCoefficient(rho);          // rho at the current psi, in the control space
      if (k > 1)
      {
         diff_psi = psi;     
         diff_psi  -= psi_prev;

         diff_rho = rho_gf;  
         diff_rho  -= rho_prev;

         diff_grad = grad;   
         diff_grad -= grad_prev;

         real_t num = InnerProduct(MPI_COMM_WORLD, diff_rho, diff_psi);
         real_t den = InnerProduct(MPI_COMM_WORLD, diff_rho, diff_grad);
         if (std::abs(den) > 1e-30)
         {
            alpha = std::min(std::max(std::abs(num / den), alpha_min), alpha_max);
         }
      }

      psi_prev = psi;  
      rho_prev = rho_gf;  
      grad_prev = grad;   // save BEFORE the line search changes psi

      // OLD Step 5 - Update design variable psi <- psi - alpha*G  (no volume projection)
      // psi.Add(-alpha, grad);
      
      // NEW Step 5 - Backtracking line search on alpha_k (replaces psi.Add(-alpha, grad))
      // alpha carries over from the last iteration: it shrinks on a rejected step and grows after a clean one.
      // psi_old == psi here (it is set at the end of the previous iteration).
      real_t resistive_loss = 0.0, shading_loss = 0.0;
      // Global objective J/J_scale at whatever state (V, rho_filter) is current.
      // J_scale is needed because the gradient is the derivative of J/J_scale.
      auto objective = [&]() -> real_t
      {
         real_t loc[2];
         loc[0] = (*(VoltageSolver->GetLinearForm()))(V);   // = ∫ s V = ∫ sigma |grad V|^2
         ParLinearForm shade_lf(&filter_fes);
         shade_lf.AddDomainIntegrator(new DomainLFIntegrator(shade_cf));
         shade_lf.Assemble();
         loc[1] = shade_lf.Sum();
         MPI_Allreduce(MPI_IN_PLACE, loc, 2, MPITypeMap<real_t>::mpi_type,
                       MPI_SUM, MPI_COMM_WORLD);
         resistive_loss = loc[0];
         shading_loss = loc[1];
         return (loc[0] + loc[1]) / J_scale;
      };
 
      real_t J_cur = objective();   // J at the current psi (Steps 1-2 already solved it)
      int n_bt = 0;                 // number of rejected steps this iteration
      for (int bt = 0; ; bt++)
      {
         // trial step
         psi = psi_old;
         psi.Add(-alpha, grad);
 
         // redo Steps 1-2 at the trial psi
         FilterSolver->SetRHSCoefficient(&rho);
         FilterSolver->Solve();
         rho_filter = *FilterSolver->GetFEMSolution();
         VoltageSolver->AssembleDiffusionBilinear();
         VoltageSolver->Solve();
         V = *VoltageSolver->GetFEMSolution();
         real_t J_trial = objective();
 
         // predicted change: (G, rho_trial - rho_old), negative for a descent step
         ParLinearForm inner_lf(&control_fes);
         inner_lf.AddDomainIntegrator(new DomainLFIntegrator(succ_diff_rho));
         inner_lf.Assemble();
         real_t predicted = InnerProduct(MPI_COMM_WORLD, inner_lf, grad);
 
         // Armijo test. J_trial and predicted are global, so every rank agrees.
         bool valid = std::isfinite(J_trial) && resistive_loss >= 0.0;
         if (valid && J_trial <= J_cur + armijo_c * predicted) { break; }
         if (bt == bt_max)
         {
            if (myid == 0)
            {
               mfem::out << "WARNING: hit max backtracks, taking smallest step." << std::endl;
            }
            break;
         }
         alpha *= bt_shrink;
         n_bt++;
      }

      // OLD Stopping test (unchanged) - these are global already in parallel
      // real_t norm_increment = zerogf.ComputeL1Error(succ_diff_rho);
      // real_t norm_reduced_gradient = norm_increment / alpha;
      // psi_old = psi;
      
      // // Stopping test (unchanged) - alpha is now the step actually taken 
      real_t norm_increment = zerogf.ComputeL1Error(succ_diff_rho);
      real_t norm_reduced_gradient = norm_increment / alpha;
      psi_old = psi;

      // Current rho
      rho_gf.ProjectCoefficient(rho);
      

      // // rho - rho_old
      // ParGridFunction diff_rho(&control_fes);
      // diff_rho = rho_gf;
      // diff_rho -= rho_old_gf;

      // // psi - psi_old
      // ParGridFunction diff_psi(&control_fes);
      // diff_psi = psi;
      // diff_psi -= psi_old;

      // // grad - grad_old
      // ParGridFunction diff_grad(&control_fes);
      // diff_grad = grad;
      // diff_grad -= grad_old;

      // Other diagnostics (resistive/shading loss were already set by objective())
      rho_gf.ProjectCoefficient(rho);
      real_t coverage = vol_form(rho_gf) / domain_area;
      real_t max_grad = grad.Normlinf();
      MPI_Allreduce(MPI_IN_PLACE, &max_grad, 1, MPITypeMap<real_t>::mpi_type,
                    MPI_MAX, MPI_COMM_WORLD);

      // Objective pieces (resistive/shading/max_grad are rank-local -> reduce)
      resistive_loss = (*(VoltageSolver->GetLinearForm()))(V);   // = ∫ s V = ∫ sigma |grad V|^2
      ParLinearForm shade_lf(&filter_fes);
      shade_lf.AddDomainIntegrator(new DomainLFIntegrator(shade_cf));
      shade_lf.Assemble();
      shading_loss = shade_lf.Sum();
      rho_gf.ProjectCoefficient(rho);
      coverage = vol_form(rho_gf) / domain_area;
      max_grad = grad.Normlinf();

      // Every rank must call these (keep them OUTSIDE the myid == 0 block)
      MPI_Allreduce(MPI_IN_PLACE, &resistive_loss, 1, MPITypeMap<real_t>::mpi_type,
                    MPI_SUM, MPI_COMM_WORLD);
      MPI_Allreduce(MPI_IN_PLACE, &shading_loss, 1, MPITypeMap<real_t>::mpi_type,
                    MPI_SUM, MPI_COMM_WORLD);
      MPI_Allreduce(MPI_IN_PLACE, &max_grad, 1, MPITypeMap<real_t>::mpi_type,
                    MPI_MAX, MPI_COMM_WORLD);

      if (myid == 0)
      {
         mfem::out << "alpha = " << alpha << "  (backtracks: " << n_bt << ")" << std::endl;
         mfem::out << "norm of the reduced gradient = " << norm_reduced_gradient << std::endl;
         mfem::out << "norm of the increment = " << norm_increment << endl;
         mfem::out << "max |grad| = " << max_grad << std::endl;
         mfem::out << "resistive loss = " << resistive_loss << std::endl;
         mfem::out << "shading loss = " << shading_loss << std::endl;
         mfem::out << "total J = " << resistive_loss + shading_loss << std::endl;
         mfem::out << "metal coverage = " << coverage << std::endl;
      }

      if (glvis_visualization)
      {
         rho_gf.ProjectCoefficient(rho);
         sout_r << "parallel " << num_procs << " " << myid << "\n";
         sout_r << "solution\n" << pmesh << rho_gf
                << "window_title 'Metal density'\n" << flush;
         if (k == 1)
         {
            sout_r << "keys Rj****c\n" << std::flush;
         }
      }
      if (paraview_output)
      {
         paraview_dc.SetCycle(k);
         paraview_dc.SetTime((real_t)k);
         paraview_dc.Save();
      }

      if (norm_reduced_gradient < ntol && norm_increment < itol)
      {
         break;
      }
   }

   // ParGridFunction rho_prev(&control_fes), psi_prev(&control_fes), grad_prev(&control_fes);
   // real_t alpha_min = 1e-6, alpha_max = 1.0;   // tune these
   // if (k > 1)
   //    {
   //       // <rho-rho_old, psi-psi_old>
   //       real_t numerator =
   //          InnerProduct(MPI_COMM_WORLD, diff_rho, diff_psi);


   //       // <rho-rho_old, grad-grad_old>
   //       real_t denominator =
   //          InnerProduct(MPI_COMM_WORLD, diff_rho, diff_grad);


   //       if (fabs(denominator) > 1e-14)
   //       {
   //          real_t alpha_trial = fabs(numerator / denominator);


   //          if (std::isfinite(alpha_trial) && alpha_trial > 0.0)
   //          {
   //                alpha = alpha_trial;
   //          }
   //       }
   //    }
   //    // Save current values for next iteration
   //    psi_old = psi;
   //    grad_old = grad;
   // }

  delete VoltageSolver;
  delete FilterSolver;
  return 0;

}