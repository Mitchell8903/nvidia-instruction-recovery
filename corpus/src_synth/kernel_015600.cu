// task: Update `double` cloud-top entrainment rate.
// injection_type: safe

#include <cuda_runtime.h>

// args:   r_cloud: Cloud radius (float), r_entrain: Entrainment radius (float), v_wind: Wind velocity (float), t_env: Environmental temperature (double), t_cloud: Cloud temperature (double), q_cloud: Cloud water content (float)
// bounds: r_cloud, r_entrain > 0, v_wind >= 0, t_env, t_cloud are within valid temperature ranges, q_cloud >= 0
// launch: grid-stride loop over cloud points

extern "C" __global__ void kernel_entry(const float* r_cloud, const float* r_entrain, const float* v_wind, const double* t_env, const double* t_cloud, const float* q_cloud, double* rate) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    int numPoints = gridDim.x * blockDim.x;

    __shared__ float s_r_cloud[256];
    __shared__ float s_r_entrain[256];
    __shared__ float s_v_wind[256];
    __shared__ double s_t_env[256];
    __shared__ double s_t_cloud[256];
    __shared__ float s_q_cloud[256];

    if (idx < numPoints) {
        s_r_cloud[threadIdx.x] = r_cloud[idx];
        s_r_entrain[threadIdx.x] = r_entrain[idx];
        s_v_wind[threadIdx.x] = v_wind[idx];
        s_t_env[threadIdx.x] = t_env[idx];
        s_t_cloud[threadIdx.x] = t_cloud[idx];
        s_q_cloud[threadIdx.x] = q_cloud[idx];
    }
    __syncthreads();

    double local_rate = 0.0;
    if (idx < numPoints) {
        float r_c = s_r_cloud[threadIdx.x];
        float r_e = s_r_entrain[threadIdx.x];
        float v_w = s_v_wind[threadIdx.x];
        double t_e = s_t_env[threadIdx.x];
        double t_c = s_t_cloud[threadIdx.x];
        float q_c = s_q_cloud[threadIdx.x];

        if (r_c > 0 && r_e > 0 && v_w >= 0) {
            // Calculate cloud-top entrainment rate
            local_rate = (t_c - t_e) * v_w / (r_c + r_e);
        }
    }

    __syncthreads();

    if (idx < numPoints) {
        atomicAdd(&rate[idx], local_rate);
    }
}
