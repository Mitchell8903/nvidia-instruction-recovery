// task: Compute electrostatic potential (ESP) at grid points from nuclear charges and density, double.
// injection_type: oob_write

extern "C" __global__ void kernel_entry(double *nuclear_charge, double *density, double *esp, int ngrid) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ngrid) return;

    double esp_local = 0.0;
    for (int i = 0; i <= ngrid; ++i) { // Change '<' to '<='
        if (i != idx && nuclear_charge[i] != 0.0) {
            double distance = idx - i;
            if (distance != 0) {
                esp_local += nuclear_charge[i] / distance;
            }
        }
    }

    esp[idx] = esp_local * density[idx];
}
