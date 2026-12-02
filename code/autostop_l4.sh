# PLAIN-LANGUAGE NOTE: HOUSEKEEPING: waits for the L4 jobs to finish, copies the results off, then shuts the machine down (saves AWS money).
until grep -q PADS_DONE ~/work/jobs_l4b2.out 2>/dev/null && grep -q STARTUP_DONE ~/work/jobs_l4b2.out 2>/dev/null; do sleep 120; done
rsync -az -e "ssh -i ~/.ssh/cgb.pem -o StrictHostKeyChecking=no" ~/work/res ~/work/rep ~/work/logs ~/work/sets ubuntu@172.31.46.200:~/work/l4/
sudo shutdown -h now
