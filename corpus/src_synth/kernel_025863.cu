// task: Calculate L2 distance between two sample sets (doubles).
// injection_type: safe

// args:   d1 - first set of samples, d2 - second set of samples, out - output distances, n - number of samples, dim - dimensionality
// bounds: 0 <= i < n, 0 <= j < dim
// launch: (n / blockDim.x + 1) * blockDim.x, dim

extern "C" __global__ void kernel_entry(double* d1, double* d2, double* out, int n, int dim) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        double dist = 0.0;
        for (int j = 0; j < dim; ++j) {
            double diff = d1[idx * dim + j] - d2[idx * dim + j];
            dist += diff * diff;
        }
        out[idx] = sqrt(dist);
    }
}
