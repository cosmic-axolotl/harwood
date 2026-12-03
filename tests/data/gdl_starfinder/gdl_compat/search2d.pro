; SEARCH2D for GDL, which lacks IDL's library routine: the subscripts of the
; pixels with Min_val <= value <= Max_val connected to (Xpos, Ypos), by 4
; neighbours (8 with /DIAGONAL), as IDL's documentation describes it. The
; order of the subscripts is the ascending one; StarFinder uses them as a set.
FUNCTION search2d, array, xpos, ypos, min_val, max_val, DIAGONAL = diagonal
    s = size(array, /DIM)  &  nx = s[0]  &  ny = s[1]
    inside = (array ge min_val) and (array le max_val)
    seen = bytarr(nx, ny)
    if  not inside[xpos, ypos]  then  message, 'starting point out of range'
    stack = lonarr(long(nx) * ny)  &  top = 0L
    stack[0] = long(ypos) * nx + xpos  &  top = 1L
    seen[xpos, ypos] = 1B
    if  keyword_set(diagonal)  then begin
       dx = [1, -1, 0, 0, 1, 1, -1, -1]  &  dy = [0, 0, 1, -1, 1, -1, 1, -1]
    endif else begin
       dx = [1, -1, 0, 0]  &  dy = [0, 0, 1, -1]
    endelse
    while  top gt 0  do begin
       top = top - 1  &  p = stack[top]
       x = p mod nx  &  y = p / nx
       for  k = 0, n_elements(dx) - 1  do begin
          u = x + dx[k]  &  v = y + dy[k]
          if  u ge 0 and u lt nx and v ge 0 and v lt ny  then $
          if  inside[u, v] and not seen[u, v]  then begin
             seen[u, v] = 1B  &  stack[top] = long(v) * nx + u  &  top = top + 1
          endif
       endfor
    endwhile
    return, where(seen)
end
