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

        const Config config(argc, argv);
        const Case setup = Case::fromConfig(config);

        const Report report(setup);
        report.banner();

        Simulation sim;
        sim.allocate();
        sim.setGeometry(setup.faceVelocity, setup.faceKind);
        sim.setProbes(setup.probes);

        // a run starts from the checkpoint when asked to, else from the
        // initial field, else from rest
        const Checkpoint checkpoint(config.caseRoot() / "checkpoint.bin");
        const bool resuming = config.flag("-restart");

        if (resuming && !checkpoint.exists())
            throw std::runtime_error("-restart: no '" + checkpoint.path().string() + "' to resume from");

        int startStep = 0;

        if (resuming) {
            std::vector<dfloat> mom;
            startStep = checkpoint.load(mom);

            if (startStep >= setup.steps)
                throw std::runtime_error("checkpoint.bin is at step " + std::to_string(startStep) +
                                         ", timeControl.nSteps is " + std::to_string(setup.steps) +
                                         ": nothing to run, raise nSteps to resume");
            sim.restore(mom);

            std::cout << "  resuming from '" << checkpoint.path().string() << "' at step "
                      << startStep << "\n\n";
        } else if (setup.field.empty()) {
            sim.initialize();
        } else {
            sim.initialize(setup.field);
        }

        if (!setup.forceField.empty()) sim.setForceField(setup.forceField);

        const int lastStep = setup.steps;
        const int resumeStep = resuming ? startStep : -1;

        // report roughly a hundred times
        const int everyProgress = std::max(1, setup.steps / 100);

        // every output, with its schedule and its file
        const Schedule conservationEvery = setup.schedule(ConservationLog::name);
        const Schedule turbulenceEvery = setup.schedule(TurbulenceLog::name);
        const Schedule spectrumEvery = setup.schedule(SpectrumLog::name);

        VtkWriter writer(config.vtiDir());
        ConservationLog conservationLog;
        TurbulenceLog turbulenceLog;
        SpectrumLog spectrumLog;
        ProbeLog probeLog;

        if (conservationEvery.enabled())
            conservationLog.open(config.quantitiesDir(), resumeStep);
        if (turbulenceEvery.enabled())
            turbulenceLog.open(config.quantitiesDir(), resumeStep);
        if (spectrumEvery.enabled()) {
            sim.enableSpectrum();
            spectrumLog.open(config.quantitiesDir(), sim.spectrumShells(), resumeStep);
        }
        if (setup.probeSchedule.enabled())
            probeLog.open(config.probesDir(), setup.probes, resumeStep);

        // the run is stepped in chunks that end on every step some output wants
        int tick = setup.steps;
        for (const Schedule &s : {setup.vti, setup.probeSchedule, setup.checkpointSchedule})
            if (s.enabled()) tick = std::gcd(tick, s.interval);
        for (const auto &object : setup.objects) tick = std::gcd(tick, object.schedule.interval);

        double stepSeconds = 0.0;
        double outputSeconds = 0.0;

        const auto emit = [&](int step) {
            const auto outputBegin = Clock::now();

            if (step % everyProgress == 0 || step == lastStep) {
                const double eta = (stepSeconds > 0 && step > startStep)
                                       ? stepSeconds * (lastStep - step) / (step - startStep)
                                       : -1.0;

                report.progress(step, seconds(Clock::now() - begin), eta);
            }

            if (conservationEvery.wants(step, lastStep))
                conservationLog.write(step, sim.conservation());

            if (turbulenceEvery.wants(step, lastStep))
                turbulenceLog.write(step, sim.turbulence(setup.force));

            if (spectrumEvery.wants(step, lastStep))
                spectrumLog.write(step, sim.spectrum());

            if (setup.probeSchedule.wants(step, lastStep))
                probeLog.write(step, sim.probes());

            const bool snapshot = setup.vti.wants(step, lastStep);
            const bool resumePoint = step > startStep && setup.checkpointSchedule.wants(step, lastStep);

            if (snapshot || resumePoint) {
                const std::vector<dfloat> mom = sim.moments();

                if (snapshot) writer.write(step, mom, setup.faceKind, setup.vtiFields);
                if (resumePoint) checkpoint.save(step, mom);
            }

            outputSeconds += seconds(Clock::now() - outputBegin);
        };

        if (!resuming) emit(0);

        std::signal(SIGINT, onInterrupt);

        int done = startStep;

        while (done < lastStep) {
            // stop at whichever comes first: the next write, the next progress
            // report, or the end of the run
            const int nextWrite = (done / tick + 1) * tick;
            const int nextProgress = (done / everyProgress + 1) * everyProgress;
            const int chunk = std::min({nextWrite, nextProgress, lastStep}) - done;

            const auto stepBegin = Clock::now();
            sim.run(chunk, setup.force);
            stepSeconds += seconds(Clock::now() - stepBegin);

            done += chunk;
            emit(done);

            if (interrupted) {
                std::cout << "\n  interrupted at step " << done << "\n";

                if (setup.checkpointSchedule.enabled()) {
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
