#!/bin/bash
# PLAIN-LANGUAGE NOTE: GPU JOB QUEUE (L4, final part): extra no-graph and padded sweeps, then the start-up study.
# L4 tail: after the main chain, the eager/padded sweeps and the start-up study (config F dropped).
cd ~/work
until grep -q L4_QUEUE_DONE jobs_l4.out; do sleep 60; done
bash jobs_extra_l4.sh
bash jobs_startup.sh l4
