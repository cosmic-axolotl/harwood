; MEDIAN(Array, /EVEN) as IDL documents it: for an even count, the mean of the two middle
; values. GDL 1.1.3's MEDIAN(/EVEN) averages the middle value with whatever its quickselect
; left beside it, which is not always the next one down (2 random arrays in 20). The
; gabarito's copies of StarFinder's routines call this instead (gdl_runner.py makes them).
FUNCTION median_even, a
    v = a[sort(a)]  &  n = n_elements(v)
    if  n mod 2 eq 1  then  return, v[n/2]
    return, (v[n/2] + v[n/2-1]) * 0.5
end
