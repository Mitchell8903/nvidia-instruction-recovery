// task: Update k-epsilon transport equations using explicit scheme (float)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float clamp(float value, float minVal, float maxVal) {
    return fmaxf(fminf(value, maxVal), minVal);
}

extern "C" __global__ void kernel_entry(
    float* u,
    float* v,
    float* w,
    float* k,
    float* epsilon,
    float* nut,
    float ReThresh,
    float Cmu,
    float C1,
    float C2,
    int nx,
    int ny,
    int nz
) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= nx || y >= ny || z >= nz) return;

    float u_central = 0.0f, v_central = 0.0f, w_central = 0.0f;
    float u_x_minus = 0.0f, u_y_minus = 0.0f, u_z_minus = 0.0f;
    float u_x_plus = 0.0f, u_y_plus = 0.0f, u_z_plus = 0.0f;

    if (x > 0) {
        u_x_minus = u[(z * ny + y) * nx + x - 1];
    } else {
        u_x_minus = clamp(u[0], 0.0f, ReThresh);
    }
    if (x < nx - 1) {
        u_x_plus = u[(z * ny + y) * nx + x + 1]; // Removed the check here
    }

    // Central difference for u
    u_central = (u_x_plus + u_x_minus) / 2.0f;

    if (y > 0) {
        u_y_minus = u[((z * ny + y - 1) * nx + x)];
    } else {
        u_y_minus = clamp(u[z * nx + x], 0.0f, ReThresh);
    }
    if (y < ny - 1) {
        u_y_plus = u[((z * ny + y + 1) * nx + x)];
    } else {
        u_y_plus = clamp(u[((nz - 1) * ny + y + 1) * nx + x], 0.0f, ReThresh);
    }

    // Central difference for v
    v_central = (u_y_plus + u_y_minus) / 2.0f;

    if (z > 0) {
        u_z_minus = u[((z - 1) * ny + y) * nx + x];
    } else {
        u_z_minus = clamp(u[(ny - 1) * nx + x], 0.0f, ReThresh);
    }
    if (z < nz - 1) {
        u_z_plus = u[((z + 1) * ny + y) * nx + x];
    } else {
        u_z_plus = clamp(u[(nz - 1) * nx + x], 0.0f, ReThresh);
    }

    // Central difference for w
    w_central = (u_z_plus + u_z_minus) / 2.0f;

    float Re_u = fabs(u_central) * 1.0f / Cmu; // Simplified assumption for Re calculation

    if (Re_u > ReThresh) {
        k[z * ny * nx + y * nx + x] = nut[z * ny * nx + y * nx + x];
        epsilon[z * ny * nx + y * nx + x] = C1 * pow(k[z * ny * nx + y * nx + x], 1.5f) / Re_u;
    } else {
        k[z * ny * nx + y * nx + x] = Cmu * pow(Re_u, 2.0f);
        epsilon[z * ny * nx + y * nx + x] = C2 * k[z * ny * nx + y * nx + x];
    }
}
