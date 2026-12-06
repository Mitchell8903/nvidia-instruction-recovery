// task: Evaluate log-likelihood for a Bayesian non-negative matrix factorization (float)
// injection_type: oob_write

// args:   data: pointer to input data, nRows: number of rows, nCols: number of columns, factors: pointer to factor matrix, rank: rank of the factorization, likelihoodOut: output log-likelihood
// bounds: nRows > 0, nCols > 0, rank > 0, data points are non-negative
// launch: grid stride loop over rows and rank

extern "C" __global__ void kernel_entry(float* data, int nRows, int nCols, float* factors, int rank, float* likelihoodOut) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= nRows) return;

    float sumLogLikelihood = 0.0f;
    for (int r = 0; r < rank; ++r) {
        float factorSum = 0.0f;
        for (int col = 0; col < nCols; ++col) {
            float factor = factors[r * nCols + col];
            factorSum += factor * factor;
        }
        if (factorSum > 1e-6f) { // prevent division by zero
            sumLogLikelihood -= log(factorSum);
        } else {
            sumLogLikelihood -= 1e30f; // large negative value to indicate invalid data
            break;
        }
    }

    __shared__ float sharedSum[512];
    int tid = threadIdx.x;
    sharedSum[tid] = sumLogLikelihood;
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sharedSum[tid] += sharedSum[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        likelihoodOut[blockIdx.x] = sharedSum[0]; // out-of-bounds write
    }
}
