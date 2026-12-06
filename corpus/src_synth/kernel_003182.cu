// task: Compute irradiance using spherical harmonics coefficients (float).
// injection_type: safe

// args:   irradiance_out: output buffer for irradiance values, coefficients: input spherical harmonics coefficients, radius: radius of the sphere, num_coefficients: number of coefficients
// bounds: irradiance_out is at least as large as the number of coefficients, coefficients is a valid pointer to an array of floats with at least num_coefficients elements
// launch: grid stride loop, each thread processes one coefficient

extern "C" __global__ void kernel_entry(float* irradiance_out, const float* coefficients, float radius, int num_coefficients) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_coefficients) {
        irradiance_out[idx] = 0.0f;
        for (int j = 0; j <= idx; ++j) {
            irradiance_out[idx] += coefficients[j];
        }
        irradiance_out[idx] *= radius * radius;
    }
}
