#include "llama.h"
#include <string>

int main(int argc, char **argv) {
    if (argc != 4) return 1;
    llama_backend_init();
    auto params = llama_model_quantize_default_params();
    params.nthread = 4;
    if (std::string(argv[3]) == "q8_0") params.ftype = LLAMA_FTYPE_MOSTLY_Q8_0;
    else if (std::string(argv[3]) == "q4_k_m") params.ftype = LLAMA_FTYPE_MOSTLY_Q4_K_M;
    else return 1;
    return llama_model_quantize(argv[1], argv[2], &params);
}
