#!/bin/bash
# get.sh ID CCD: one CCD of a raw dark from CADC, public frames only
f=/dev/shm/md/$1d_$(printf %02d $2).fits.fz; [ -s "$f" ] && exit 0
for k in 1 2 3; do c=$(curl -s -L -m 120 -o "$f.part" -w '%{http_code}' "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/raven/files/cadc:CFHT/$1d.fits.fz?SUB=%5B$2%5D"); if [ "$c" = 200 ]; then mv "$f.part" "$f"; exit 0; fi; [ "$c" = 403 ] || [ "$c" = 400 ] || [ "$c" = 404 ] && break; sleep 2; done
rm -f "$f.part"; echo "$1 $2 $c" >> failed.txt
