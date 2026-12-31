#!/bin/bash
# tap.sh "ADQL" OUT.csv : a public query of CADC's table of observations
curl -sS -m 90 -L "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/argus/sync" --data-urlencode "REQUEST=doQuery" --data-urlencode "LANG=ADQL" --data-urlencode "FORMAT=csv" --data-urlencode "QUERY=$1" -o "$2"; head -c 3000 "$2"; echo; wc -l "$2"
