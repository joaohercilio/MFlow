#include "case/Case.hpp"
#include "output/Report.hpp"
#include "output/Checkpoint.hpp"
#include "Simulation.hpp"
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

        // load configuration from dict file
        const Config config(argc, argv);
        const Case setup = Case::fromConfig(config);

        // print simulation report
        const Report report(setup);
        report.banner();

        Simulation sim;

        // allocate memory on GPU for
        sim.allocate();
        // set all geometry information and send it to GPU
        sim.setGeometry(setup.regionId, setup.faceVelocity, setup.faceKind);
        // sets probes coordinates on GPU memory
        sim.setProbes(setup.probes);

        // sets the checkpoint file path
        const Checkpoint checkpoint(config.caseRoot() / setup.checkpointFile);
        const bool resuming = config.flag("-restart") && checkpoint.exists();

        int startStep = 0;

        // initialization of the moments based on checkpoint / initial density,velocity fields provided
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

        if (!setup.forceField.empty()) sim.setForceField(setup.forceField);

        VtkWriter writer(config.outputDir());


        const int firstStep = startStep;
        const int lastStep = setup.steps;

        // report roughly a hundred times
        const int everyProgress = std::max(1, setup.steps / 100);

        // lists all solid bodies by id
        std::vector<int> solidRegions;
        for (size_t r = 0; r < setup.regionNames.size(); ++r)
            if (!setup.regionNames[r].empty())
                solidRegions.push_back(static_cast<int>(r));

        // sets save intervals for diverse quantities
        const Schedule conservationEvery = setup.schedule(ConservationLog::name);
        const Schedule turbulenceEvery = setup.schedule(TurbulenceLog::name);
        const Schedule forcesEvery = setup.schedule(ForcesLog::name);

        ConservationLog conservationLog;
        TurbulenceLog turbulenceLog;
        ForcesLog forcesLog;
        ProbeLog probeLog;

        const int resumeStep = resuming ? startStep : -1;

        SpectrumLog spectrumLog;
        if (setup.spectrumSchedule.interval > 0) {
            sim.enableSpectrum();
            spectrumLog.open(config.quantitiesDir(), sim.spectrumShells(), resumeStep);
        }


        // creates files for each global quantity being calculated
        if (conservationEvery.interval > 0)
            conservationLog.open(config.quantitiesDir(), resumeStep);
        if (turbulenceEvery.interval > 0)
            turbulenceLog.open(config.quantitiesDir(), resumeStep);
        if (forcesEvery.interval > 0 && !solidRegions.empty())
            forcesLog.open(config.quantitiesDir(), solidRegions, setup.regionNames, resumeStep);
        if (setup.probeSchedule.interval > 0)
            probeLog.open(config.probesDir(), setup.probes, resumeStep);

        int tick = setup.steps;
        for (const auto &object : setup.objects) tick = std::gcd(tick, object.schedule.interval);
        if (setup.saveVTI.interval > 0) tick = std::gcd(tick, setup.saveVTI.interval);
        if (setup.probeSchedule.interval > 0) tick = std::gcd(tick, setup.probeSchedule.interval);
        if (setup.checkpointSchedule.interval > 0)
            tick = std::gcd(tick, setup.checkpointSchedule.interval);
        if (setup.spectrumSchedule.interval > 0)
            tick = std::gcd(tick, setup.spectrumSchedule.interval);
        if (tick <= 0) tick = setup.steps;

        double stepSeconds = 0.0;
        double outputSeconds = 0.0;

        const auto emit = [&](int step) {
            const auto outputBegin = Clock::now();

            if (step % everyProgress == 0 || step == setup.steps) {
                const double eta = (stepSeconds > 0 && step > startStep)
                                       ? stepSeconds * (setup.steps - step) / (step - startStep)
                                       : -1.0;

                report.progress(step, seconds(Clock::now() - begin), eta);
            }

            if (conservationEvery.wants(step, firstStep, lastStep))
                conservationLog.write(step, sim.conservation());

            if (turbulenceEvery.wants(step, firstStep, lastStep))
                turbulenceLog.write(step, sim.turbulence(setup.force));

            if (forcesEvery.wants(step, firstStep, lastStep) && !solidRegions.empty()) {
                std::vector<RegionForce> forces;
                forces.reserve(solidRegions.size());
                for (const int r : solidRegions) forces.push_back(sim.forces(r));
                forcesLog.write(step, forces);
            }

            if (setup.probeSchedule.wants(step, firstStep, lastStep))
                probeLog.write(step, sim.probes());

            const bool snapshot = setup.saveVTI.wants(step, firstStep, lastStep);

            if (setup.spectrumSchedule.wants(step, firstStep, lastStep))
                spectrumLog.write(step, sim.spectrum());

            const bool resumePoint = step > startStep &&
                                     setup.checkpointSchedule.wants(step, firstStep, lastStep);

            if (snapshot || resumePoint) {
                const std::vector<dfloat> mom = sim.moments();

                if (snapshot) writer.write(step, mom, setup.regionId, setup.faceKind, setup.vtiFields);
                if (resumePoint) checkpoint.save(step, mom);
            }

            outputSeconds += seconds(Clock::now() - outputBegin);
        };

        if (!resuming) emit(0);

        std::signal(SIGINT, onInterrupt);

        int done = startStep;

        while (done < setup.steps) {
            // stop at whichever comes first: the next write, the next progress
            // report, or the end of the run
            const int nextWrite = (done / tick + 1) * tick;
            const int nextProgress = (done / everyProgress + 1) * everyProgress;
            const int chunk = std::min({nextWrite, nextProgress, setup.steps}) - done;

            const auto stepBegin = Clock::now();
            sim.run(chunk, setup.force);
            stepSeconds += seconds(Clock::now() - stepBegin);

            done += chunk;
            emit(done);

            if (interrupted) {
                std::cout << "\n  interrupted at step " << done << "\n";

                if (setup.checkpointSchedule.interval > 0) {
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
