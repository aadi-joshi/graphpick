#!/bin/bash
# PLAIN-LANGUAGE NOTE: HOUSEKEEPING: sets up the T4 machine and its result-syncing script.
until grep -q SETUP_DONE ~/setup.log; do sleep 15; done
cat > ~/sync.sh <<'EOS'
while true; do rsync -az -e "ssh -i ~/.ssh/cgb.pem -o StrictHostKeyChecking=no" ~/work/res ~/work/rep ~/work/logs ~/work/sets ubuntu@172.31.46.200:~/work/t4/ 2>/dev/null; sleep 180; done
EOS
cd ~/work
setsid nohup bash ~/sync.sh > /dev/null 2>&1 < /dev/null &
setsid nohup bash jobs_t4b.sh > jobs_t4b.out 2>&1 < /dev/null &
sed -i 's/jobs_\$G.out/jobs_${G}b.out/' jobs_extra.sh
setsid nohup bash jobs_extra.sh t4 > jobs_extra.out 2>&1 < /dev/null &
echo LAUNCHED
