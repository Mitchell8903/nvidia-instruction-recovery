// task: Calculate dihedral angle derivatives for geometry optimization (double).
// injection_type: oob_read

extern "C" __global__ void kernel_entry(double* p0, double* p1, double* p2, double* p3) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < 4) return; // Only compute for points that are part of the dihedral angle

    // Calculate vectors
    double v1[3] = {p1[idx-1] - p0[idx-1], p1[idx-1] - p0[idx-1], p1[idx-1] - p0[idx-1]};
    double v2[3] = {p2[idx] - p1[idx], p2[idx] - p1[idx], p2[idx] - p1[idx]};
    double v3[3] = {p3[idx+1] - p2[idx+1], p3[idx+1] - p2[idx+1], p3[idx+1] - p2[idx+1]};

    // Calculate cross products
    double cp12[3];
    double cp23[3];
    cp12[0] = v1[1]*v2[2] - v1[2]*v2[1];
    cp12[1] = v1[2]*v2[0] - v1[0]*v2[2];
    cp12[2] = v1[0]*v2[1] - v1[1]*v2[0];
    cp23[0] = v2[1]*v3[2] - v2[2]*v3[1];
    cp23[1] = v2[2]*v3[0] - v2[0]*v3[2];
    cp23[2] = v2[0]*v3[1] - v2[1]*v3[0];

    // Calculate dot products
    double dp12 = v1[0]*cp23[0] + v1[1]*cp23[1] + v1[2]*cp23[2];
    double dp23 = v2[0]*cp12[0] + v2[1]*cp12[1] + v2[2]*cp12[2];

    // Calculate dihedral angle cosine
    double cos_dihedral = dp12 / (sqrt(dp12 * dp12) * sqrt(dp23 * dp23));

    // Calculate dihedral angle derivative
    double sin_dihedral = sqrt(1.0 - cos_dihedral * cos_dihedral);
    double dcos_dp1 = cp23[0] / (dp12 * sin_dihedral);
    double dcos_dp2 = -cp12[0] / (dp23 * sin_dihedral);
    double dcos_dp3 = cp23[0] / (dp23 * sin_dihedral);

    // Write results to global memory
    p0[idx] = dcos_dp1;
    p1[idx] = dcos_dp2;
    p2[idx+1] = dcos_dp3; // OOB read here: idx+1 instead of idx
}
