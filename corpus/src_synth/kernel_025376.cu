// task: Evaluate single XGBoost tree prediction (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data - input feature values, n_features - number of features, tree - decision tree structure, n_nodes - number of nodes in the tree, output - output prediction
// bounds: n_features > 0, n_nodes > 0, data size is at least n_features * max_rows, output size >= max_rows
// launch: grid-stride loop over rows, each thread processes one row

extern "C" __global__ void kernel_entry(const float* data, int n_features, const int* tree, int n_nodes, float* output) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= gridDim.x * blockDim.x) return;

    int node = 0;
    while (node < n_nodes) {
        int feature_index = tree[node * 2];
        float threshold = tree[node * 2 + 1];

        if (feature_index == -1) {
            output[row] = static_cast<float>(tree[node * 2 + 2]);
            return;
        }

        if (data[row * n_features + feature_index] < threshold) {
            node = tree[node * 2 + 3];
        } else {
            node = tree[node * 2 + 4];
        }
    }
}
