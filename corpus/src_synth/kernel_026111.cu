// task: Evaluate log-likelihood for a robust regression model (float, Student-t likelihood)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x - input data (N floats), y - target values (N floats), mu - means (N floats), sigma - scales (N floats), nu - degrees of freedom (N floats)
// bounds: N > 0, all arrays have same length
// launch: grid-stride loop over i, each thread handles one element

__device__ float student_t_pdf(float x, float y, float mu, float sigma, float nu) {
    float diff = (x - y);
    float t_stat = diff / sigma;
    return ((nu + 1.0f) / (2 * M_PI * sigma)) * pow((1 + (t_stat * t_stat) / nu), -(nu + 1.0f) / 2.0f);
}

extern "C" __global__ void kernel_entry(float* x, float* y, float* mu, float* sigma, float* nu, int N, float* output) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        output[i] = student_t_pdf(x[i], y[i], mu[i], sigma[i], nu[i]);
    }
}
