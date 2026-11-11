# test/test_ecr_local_frame.jl
#
# Regression test for ECR/CECR assembly on small elements away from the
# origin. The ECR space P1 + span{|x|^2} and its DOFs are invariant under
# translation and isotropic scaling, so for the affine image x -> s*x + b
# of a mesh the matrices must satisfy A_t = s^(d-2) A and M_t = s^d M.
# Forming the quadratic moments of |x|^2 in global coordinates cancels
# catastrophically on such elements (relative error ~ (|b|/(s*h))^2 * eps).
# The tolerance 1e-7 is far above the rounding of the transformed node
# coordinates (~ eps*|b|/(s*h) ~ 1e-9 here).

using Test
using LinearAlgebra: norm
using VFEM: mesh2d_load, mesh_load_from_folder,
            create_matrix_enriched_crouzeix_raviart, create_matrix_ecr,
            create_matrix_cecr, create_matrix_ecr_3d, create_matrix_cecr_3d

_lf_relerr(X, Y) = norm(X - Y) / norm(Y)

@testset "ECR assembly: translation/scaling invariance (local frame)" begin
    s = 1e-6
    sq = joinpath(@__DIR__, "fixtures", "unit_square_8x8")
    cube = joinpath(@__DIR__, "fixtures", "cube_r1")

    @testset "2D Bernstein path (ECR and CECR)" begin
        m = mesh2d_load(sq)
        A, M, _ = create_matrix_enriched_crouzeix_raviart(m)
        mt = mesh2d_load(sq)
        mt.nodes .= mt.nodes .* s .+ [2.0 0.0]
        At, Mt, _ = create_matrix_enriched_crouzeix_raviart(mt)
        @test _lf_relerr(At, A) < 1e-7
        @test _lf_relerr(Mt ./ s^2, M) < 1e-7
        c = fill(-3.0, m.nt)
        Ac, Mc, _ = create_matrix_cecr(m, c)
        Act, Mct, _ = create_matrix_cecr(mt, c ./ s^2)
        @test _lf_relerr(Act, Ac) < 1e-7
        @test _lf_relerr(Mct ./ s^2, Mc) < 1e-7
    end

    @testset "2D legacy monomial path" begin
        m = mesh2d_load(sq)
        A, M = create_matrix_ecr(m)
        mt = mesh2d_load(sq)
        mt.nodes .= mt.nodes .* s .+ [2.0 0.0]
        At, Mt = create_matrix_ecr(mt)
        @test _lf_relerr(At, A) < 1e-7
        @test _lf_relerr(Mt ./ s^2, M) < 1e-7
    end

    @testset "3D (ECR and CECR)" begin
        m = mesh_load_from_folder(cube)
        A, M, _ = create_matrix_ecr_3d(m)
        mt = mesh_load_from_folder(cube)
        mt.NodeList .= mt.NodeList .* s .+ [2.0 0.0 0.0]
        At, Mt, _ = create_matrix_ecr_3d(mt)
        @test _lf_relerr(At ./ s, A) < 1e-7
        @test _lf_relerr(Mt ./ s^3, M) < 1e-7
        c = fill(-3.0, m.NumElt)
        Ac, Mc, _ = create_matrix_cecr_3d(m, c)
        Act, Mct, _ = create_matrix_cecr_3d(mt, c ./ s^2)
        @test _lf_relerr(Act ./ s, Ac) < 1e-7
        @test _lf_relerr(Mct ./ s^3, Mc) < 1e-7
    end
end
