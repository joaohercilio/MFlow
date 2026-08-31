#include "case/Case.hpp"
#include "output/Report.hpp"
#include "output/Checkpoint.hpp"
#include "include/Simulation.hpp"
#include "output/VtkWriter.hpp"

#include <algorithm>
#include <chrono>
#include <csignal>
#include <iostream>
#include <numeric>
#include <vector>

namespace
{
volatile std::sig_atomic_t interrupted = 0;

void onInterrupt(int signal)
{
    interrupted = 1;
    std::signal(signal, SIG_DFL);
}
}

int main(int argc, char **argv)
{
    using Clock = std::chrono::steady_clock;
    const auto seconds = [](Clock::duration d) {
        return std::chrono::duration<double>(d).count();
    };
    try {
        const auto begin = Clock::now();

        const Config config(argc, argv);
        const Case setup = Case::fromConfig(config);

        const Report report(setup);
        report.banner();

        Simulation sim;
        sim.allocate();
        sim.setGeometry(setup.regionId, setup.regionVelocity, setup.domainNormal, setup.nodeKind);
        sim.setProbes(setup.probes);

        const Checkpoint checkpoint(config.caseRoot() / setup.checkpointFile);
        const bool resuming = config.flag("-restart") && checkpoint.exists();

        int startStep = 0;

        if (resuming) {
            std::vector<dfloat> mom;
            startStep = checkpoint.load(mom);
            sim.restore(mom);

            std::cout << "  resuming from '" << checkpoint.path().string() << "' at step "
                      << startStep << "\n\n";
        } else if (setup.field.empty()) {
            sim.initialize(setup.u0[0], setup.u0[1], setup.u0[2]);
        } else {
            sim.initialize(setup.field);
        }

        VtkWriter writer(config.outputDir());

        const int everyConservation = setup.interval(ConservationLog::name);
        const int everyTurbulence = setup.interval(TurbulenceLog::name);
        const int everyForces = setup.interval(ForcesLog::name);
        const int everyFields = setup.interval("fields");

        std::vector<int> solidRegions;
        for (size_t r = 0; r < setup.regionNames.size(); ++r)
            if (setup.nodeKind[r] == NODE_SOLID && !setup.regionNames[r].empty())
                solidRegions.push_back(static_cast<int>(r));

        ConservationLog conservationLog;
        TurbulenceLog turbulenceLog;
        ForcesLog forcesLog;
        ProbeLog probeLog;

        const int resumeStep = resuming ? startStep : -1;

        if (everyConservation > 0) conservationLog.open(config.quantitiesDir(), resumeStep);
        if (everyTurbulence > 0) turbulenceLog.open(config.quantitiesDir(), resumeStep);
        if (everyForces > 0 && !solidRegions.empty())
            forcesLog.open(config.quantitiesDir(), solidRegions, setup.regionNames, resumeStep);
        if (setup.probeInterval > 0)
            probeLog.open(config.probesDir(), setup.probes, resumeStep);

        int tick = setup.steps;
        for (const auto &object : setup.objects) tick = std::gcd(tick, object.writeInterval);
        if (setup.probeInterval > 0) tick = std::gcd(tick, setup.probeInterval);
        if (setup.checkpointInterval > 0) tick = std::gcd(tick, setup.checkpointInterval);
        if (tick <= 0) tick = setup.steps;

        double stepSeconds = 0.0;
        double outputSeconds = 0.0;

        const auto emit = [&](int step) {
            const auto outputBegin = Clock::now();

            if (everyConservation > 0 && step % everyConservation == 0) {
                const Conservation c = sim.conservation();

                const double eta = (stepSeconds > 0 && step > startStep)
                                       ? stepSeconds * (setup.steps - step) / (step - startStep)
                                       : -1.0;

                report.step(step, c, eta);
                conservationLog.write(step, c);
            }

            if (everyTurbulence > 0 && step % everyTurbulence == 0)
                turbulenceLog.write(step, sim.turbulence());

            if (everyForces > 0 && step % everyForces == 0) {
                std::vector<RegionForce> forces;
                forces.reserve(solidRegions.size());
                for (const int r : solidRegions) forces.push_back(sim.forces(r));
                forcesLog.write(step, forces);
            }

            if (setup.probeInterval > 0 && step % setup.probeInterval == 0)
                probeLog.write(step, sim.probes());

            const bool snapshot = everyFields > 0 && step % everyFields == 0;
            const bool resumePoint = setup.checkpointInterval > 0 && step > startStep &&
                                     step % setup.checkpointInterval == 0;

            if (snapshot || resumePoint) {
                const std::vector<dfloat> mom = sim.moments();

                if (snapshot) writer.write(step, mom, setup.regionId, setup.nodeKind);
                if (resumePoint) checkpoint.save(step, mom);
            }

            outputSeconds += seconds(Clock::now() - outputBegin);
        };

        if (!resuming) emit(0);

        std::signal(SIGINT, onInterrupt);

        int done = startStep;

        while (done < setup.steps) {
            const int chunk = std::min(tick, setup.steps - done);

            const auto stepBegin = Clock::now();
            sim.run(chunk, setup.force);
            stepSeconds += seconds(Clock::now() - stepBegin);

            done += chunk;
            emit(done);

            if (interrupted) {
                std::cout << "\n  interrupted at step " << done << "\n";

                if (setup.checkpointInterval > 0) {
                    checkpoint.save(done, sim.moments());
                    std::cout << "  wrote '" << checkpoint.path().string()
                              << "', resume with -restart\n";
                }

                std::cout << "\n";
                break;
            }
        }

        report.summary(done - startStep, seconds(Clock::now() - begin), stepSeconds,
                       outputSeconds);

        sim.release();
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "error: " << error.what() << "\n";
        return 1;
    }
}
