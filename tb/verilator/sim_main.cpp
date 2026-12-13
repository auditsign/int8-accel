// sim_main.cpp - Verilator command-script harness for accel_top (PROJECT_B_PLAN.md section 2.4).
//
// Usage: Vaccel_top <script.cmd> <max_cycles> [trace.vcd]
// Commands (one per line, '#' starts a comment):
//   W <addr hex> <data hex>              bus write
//   R <addr hex> <expect hex|*>          bus read, optional check
//   WAIT_DONE <max_cycles dec>           poll STATUS.DONE, fail on timeout
//   DUMP <addr hex> <nwords dec> <file>  read a range into a hex file (one word per line)
//   PERF <file>                          write the PERF_* registers as JSON
//   END
// The run ends with exactly one line: RESULT PASS | RESULT FAIL <reason> | RESULT TIMEOUT cycles=<n>.
// Every run is bounded by max_cycles (global limit) and every WAIT_DONE by its own limit.
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>

#include "Vaccel_top.h"
#include "verilated.h"
#if VM_TRACE
#include "verilated_vcd_c.h"
#endif

static Vaccel_top* top = nullptr;
static uint64_t cyc = 0;
static uint64_t max_cyc = 0;
#if VM_TRACE
static VerilatedVcdC* tfp = nullptr;
#endif

static void finish(const std::string& result) {
    std::printf("SIM cycles=%" PRIu64 "\n", cyc);
    std::printf("RESULT %s\n", result.c_str());
    std::fflush(stdout);
#if VM_TRACE
    if (tfp) tfp->close();
#endif
    top->final();
    std::exit(result == "PASS" ? 0 : 1);
}

// One clock cycle: inputs set by the caller are sampled at the rising edge.
static void tick() {
    top->clk = 0;
    top->eval();
#if VM_TRACE
    if (tfp) tfp->dump(cyc * 10);
#endif
    top->clk = 1;
    top->eval();
#if VM_TRACE
    if (tfp) tfp->dump(cyc * 10 + 5);
#endif
    cyc++;
    if (cyc > max_cyc) {
        char buf[64];
        std::snprintf(buf, sizeof buf, "TIMEOUT cycles=%" PRIu64, cyc);
        finish(buf);
    }
}

static void bus_write(uint32_t addr, uint32_t data) {
    top->bus_addr = addr;
    top->bus_wdata = data;
    top->bus_we = 1;
    top->bus_re = 0;
    tick();
    top->bus_we = 0;
}

// Read data and bus_rvalid are valid right after the edge that sampled bus_re.
static uint32_t bus_read(uint32_t addr) {
    top->bus_addr = addr;
    top->bus_we = 0;
    top->bus_re = 1;
    tick();
    top->bus_re = 0;
    if (!top->bus_rvalid) finish("FAIL bus_rvalid not asserted");
    return top->bus_rdata;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <script.cmd> <max_cycles> [trace.vcd]\n", argv[0]);
        return 2;
    }
    Verilated::commandArgs(argc, argv);
    top = new Vaccel_top;
    max_cyc = std::strtoull(argv[2], nullptr, 10);
#if VM_TRACE
    if (argc > 3) {
        Verilated::traceEverOn(true);
        tfp = new VerilatedVcdC;
        top->trace(tfp, 99);
        tfp->open(argv[3]);
    }
#endif
    std::ifstream in(argv[1]);
    if (!in) {
        std::printf("RESULT FAIL cannot open %s\n", argv[1]);
        return 1;
    }
    top->clk = 0;
    top->rst = 1;
    top->bus_we = 0;
    top->bus_re = 0;
    top->bus_addr = 0;
    top->bus_wdata = 0;
    for (int i = 0; i < 4; i++) tick();
    top->rst = 0;
    tick();

    std::string line;
    int lineno = 0;
    while (std::getline(in, line)) {
        lineno++;
        size_t hash = line.find('#');
        if (hash != std::string::npos) line = line.substr(0, hash);
        std::istringstream ss(line);
        std::string cmd;
        if (!(ss >> cmd)) continue;
        if (cmd == "W") {
            std::string a, d;
            ss >> a >> d;
            bus_write(std::stoul(a, nullptr, 16), std::stoul(d, nullptr, 16));
        } else if (cmd == "R") {
            std::string a, e;
            ss >> a >> e;
            uint32_t addr = std::stoul(a, nullptr, 16);
            uint32_t got = bus_read(addr);
            if (e != "*") {
                uint32_t exp = std::stoul(e, nullptr, 16);
                if (got != exp) {
                    char buf[128];
                    std::snprintf(buf, sizeof buf, "FAIL line %d: R %05x got %08x expected %08x",
                                  lineno, addr, got, exp);
                    finish(buf);
                }
            }
        } else if (cmd == "WAIT_DONE") {
            uint64_t limit = 0;
            ss >> limit;
            uint64_t start = cyc;
            while (!(bus_read(0x04) & 2u)) {
                if (cyc - start > limit) {
                    char buf[96];
                    std::snprintf(buf, sizeof buf, "FAIL line %d: WAIT_DONE timeout after %" PRIu64
                                  " cycles", lineno, cyc - start);
                    finish(buf);
                }
            }
        } else if (cmd == "DUMP") {
            std::string a, file;
            uint64_t n = 0;
            ss >> a >> n >> file;
            uint32_t addr = std::stoul(a, nullptr, 16);
            FILE* f = std::fopen(file.c_str(), "w");
            if (!f) finish("FAIL cannot open dump file " + file);
            for (uint64_t i = 0; i < n; i++) std::fprintf(f, "%08x\n", bus_read(addr + 4 * i));
            std::fclose(f);
        } else if (cmd == "PERF") {
            std::string file;
            ss >> file;
            uint32_t c = bus_read(0x28), m = bus_read(0x2C), s = bus_read(0x30);
            FILE* f = std::fopen(file.c_str(), "w");
            if (!f) finish("FAIL cannot open perf file " + file);
            std::fprintf(f, "{\"cycles\": %u, \"mac_active\": %u, \"stalls\": %u}\n", c, m, s);
            std::fclose(f);
        } else if (cmd == "END") {
            finish("PASS");
        } else {
            finish("FAIL line " + std::to_string(lineno) + ": unknown command " + cmd);
        }
    }
    finish("FAIL script ended without END");
    return 1;
}
