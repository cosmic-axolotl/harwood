"""The lists, and what is asked of IRAF: a case is a task, its arguments as IRAF's cl takes
them, and the file that goes in its standard input."""

FILES = {
    "nums.txt": "12.31\n# magnitudes\n12.35\n\n12.28\nINDEF\n12.40\nfaint\n12.33 0.02\n",
    "more.txt": "12.5\n12.1\n",
    "one.txt": "7.25\n",
    "empty.txt": "",
    "none.txt": "# nothing\n",
    "same.txt": "3.1\n3.1\n3.1\n",
    "big.txt": "2446000.5\n2446001.5\n2446003.5\n",
    "sexa.txt": "12:30:00\n13:00\n-0:30\n1e2\n2d1\n",
    "wave.txt": "".join(f"{(k * 37) % 23 + 0.5} {((k * k) % 17) * 1.25 - 3}\n"
                        for k in range(23)),
    "ones.txt": "# y\n" + "".join(f"{(k * 11) % 7 + 0.1 * k:.1f}\n" for k in range(12)),
    "mixed.txt": "1 10\n20\n3 30\n\n# rest\n4 40 9\n50\n",
    "gaps.txt": "1 10\n2 INDEF\n3 30\n4 40\n5 50\n",
    "stars.txt": ("# x y name\n"
                  "35.7 389.2 A1  12.5\n"
                  "  100.25   200.125   B2  13.1\n"
                  "\n"
                  "12\t34\tC3\n"
                  "INDEF 10.0 D4\n"
                  "1.5e2 2.5E1 E5 9\n"
                  "7 8  \n"
                  "x7 8 bad\n"
                  "7 y8 bad\n"
                  "9\n"
                  "-0.001 123456.789 F6\n"
                  "400 400 centre\n"),
    "swap.txt": "S1 1.25 x 7.5\nS2 -3 x 0\nS3 10:30:00 x 1.0\n",
    "columns.txt": "# a b c\n1 10 one\n2 20 'two words'\n\n3 30\n  4\t40 four five\n # five\n",
    "wide.txt": " ".join(str(k) for k in range(1, 13)) + "\n",
    "names.txt": "\n".join(["ngc660", "m92", "m51", "", "   ", "a long name here", "ic10",
                            "m31", "m33", "  indented", "ngc1068", "tab\there", "vega",
                            "m13", "m3"]) + "\n",
    "longname.txt": "short\n" + "0123456789" * 9 + "\nlast\n",
    "single.txt": "only\n",
    "code.x": ("# a comment\n"
               "int procedure foo (a, b)\n"
               "\n"
               "\n"
               "real\tx[10]\t# another\n"
               "begin\n"
               "\tx[1] = 3.5e-2 + 0x1F * 17b / 12:30:15.5\n"
               "\tif (x[1] >= 2 && !done) call printf (\"n = %d\\n\\t\\\"q\\\"\\n\")\n"
               "\tc = 'a' + '\\n' + '\\101'  # tick\n"
               "\ty = -5 - INDEF ** 2.; z$w = _a.b @ `c`\n"
               "\ts = \"\"\n"
               "end\n"),
    "c.txt": "a = 1 /* gone */ + 2\nb = 3 // 4\n{ c } d\n",
    "strings.txt": "a \"one two\" b\n\"\"\n'c d' e\n\"tab\\there\" \\\\ x\\ y\n",
    "open.txt": "start \"not closed\nnext line\n",
    "tick.txt": "don't stop\n'tis here\nafter\n",
    "long.c": "a /* one\ntwo */ b\nc /* never\nended\n",
    "header.x": "#---- title\n## x\na #\nb\n",
    "odd.txt": "5. 1\n+3 2\n1.2abc 3\n17b 4\n0x1F 5\n1e2 6\n1d1 7\n-0:30 8\n.5 9\n1 2abc\n",
    "huge.txt": "1e20\n3e20\n",
    "tiny.txt": "1.5e-7\n2.5e-7\n",
    "ties.txt": "".join(f"{(k * 5) % 4} {k}\n" for k in range(20)),
    "dup.txt": "a\na\nb\nb\nb\na\n\n\nc \nc\n",
    "dup2.txt": "x\nx\nx",
    "reads.txt": ("234.435 78.9292 1 : radius 7\n"
                  "# a note\n"
                  "67.2822 282.319 1 \\40\n"
                  "\n"
                  "  5 6 1 q\n"
                  "1.5 2.5 1 a\n"),
}

CASES = {
    # average and its sample: those with a letter run one after the other. A list that begins
    # with a word makes IRAF ask for a number for ever, so none does
    "av_a_new": ("average", "", "nums.txt"),
    "av_b_add": ("average", "add", "more.txt"),
    "av_c_sub": ("average", "sub", "more.txt"),
    "av_d_subtract": ("average", "subtract", "nums.txt"),
    "av_e_word": ("average", "new_sample", "nums.txt"),
    "av_one": ("average", "", "one.txt"),
    "av_none": ("average", "", "empty.txt"),
    "av_same": ("average", "", "same.txt"),
    "av_big": ("average", "", "big.txt"),
    "av_sexa": ("average", "", "sexa.txt"),
    "av_two": ("average", "", "wave.txt"),
    "av_huge": ("average", "", "huge.txt"),
    "av_tiny": ("average", "", "tiny.txt"),
    # running averages
    "ra_odd": ("raverage", "odd.txt 1", None),
    "ra_ties": ("raverage", "ties.txt 3 sort+", None),
    "ra_ties_file": ("raverage", "wave.txt 7 sort+", None),
    "ra": ("raverage", "wave.txt 5", None),
    "ra_env": ("raverage", "wave.txt 5 nsig=2", None),
    "ra_sort": ("raverage", "wave.txt 5 sort+ nsig=3", None),
    "ra_one_col": ("raverage", "ones.txt 4", None),
    "ra_one_sort": ("raverage", "ones.txt 4 sort+", None),
    "ra_stdin": ("raverage", "STDIN 5", "wave.txt"),
    "ra_stdin_sort": ("raverage", "STDIN 5 sort+", "wave.txt"),
    "ra_stdin_one": ("raverage", "STDIN 4", "ones.txt"),
    "ra_stdin_one_sort": ("raverage", "STDIN 4 sort+", "ones.txt"),
    "ra_window": ("raverage", "ones.txt 50 nsig=1", None),
    "ra_exact": ("raverage", "ones.txt 12", None),
    "ra_unit": ("raverage", "ones.txt 1", None),
    "ra_mixed": ("raverage", "mixed.txt 2", None),
    "ra_none": ("raverage", "none.txt 3", None),
    "ra_none_env": ("raverage", "none.txt 3 nsig=1", None),
    "ra_gaps": ("raverage", "gaps.txt 2", None),
    "ra_big": ("raverage", "big.txt 2", None),
    # columns
    "co": ("columns", "columns.txt 3 outroot=@", None),
    "co_two": ("columns", "columns.txt 2 outroot=@", None),
    "co_more": ("columns", "columns.txt 5 outroot=@", None),
    "co_wide": ("columns", "wide.txt 12 outroot=@", None),
    # lintran
    "li": ("lintran", "stars.txt", None),
    "li_shift": ("lintran", "stars.txt x1=35.7 y1=389.2 x2=36.9 y2=400.0", None),
    "li_scale": ("lintran", "stars.txt xscale=2 yscale=-0.5", None),
    "li_rot": ("lintran", "stars.txt x1=400.5 y1=400.5 x2=400.5 y2=400.5 angle=90", None),
    "li_rad": ("lintran", "stars.txt angle=0.5 radians+", None),
    "li_digits": ("lintran", "stars.txt x2=0.123456789 min_sig=8", None),
    "li_one_digit": ("lintran", "stars.txt x2=0.123456789 min_sig=1", None),
    "li_fields": ("lintran", "swap.txt xfield=2 yfield=4 x2=1", None),
    "li_back": ("lintran", "swap.txt xfield=4 yfield=2 angle=30 xscale=3", None),
    "li_same": ("lintran", "swap.txt xfield=2 yfield=2 x2=1 y2=5", None),
    "li_odd": ("lintran", "odd.txt", None),
    "li_two": ("lintran", "swap.txt,stars.txt xfield=4 yfield=2", None),
    "li_stdin": ("lintran", "STDIN x2=3.4 y2=-1.3", "stars.txt"),
    # table
    "ta": ("table", "names.txt", None),
    "ta_cols": ("table", "names.txt ncols=2", None),
    "ta_many": ("table", "names.txt ncols=20", None),
    "ta_edges": ("table", "names.txt first_col=1 last_col=50", None),
    "ta_max": ("table", "names.txt maxstrlen=4", None),
    "ta_long": ("table", "longname.txt", None),
    "ta_two": ("table", "names.txt,single.txt", None),
    "ta_single": ("table", "single.txt", None),
    "ta_stdin": ("table", "STDIN ncols=3", "names.txt"),
    "ta_none": ("table", "empty.txt", None),
    # tokens
    "to": ("tokens", "code.x", None),
    "to_no_newlines": ("tokens", "code.x newlines-", None),
    "to_comments": ("tokens", "code.x ignore-", None),
    "to_c": ("tokens", 'c.txt begin="/*" end="*/"', None),
    "to_slashes": ("tokens", 'c.txt begin="//"', None),
    "to_braces": ("tokens", 'c.txt begin="{" end="}"', None),
    "to_two": ("tokens", "c.txt,strings.txt", None),
    "to_strings": ("tokens", "strings.txt", None),
    "to_long": ("tokens", 'long.c begin="/*" end="*/"', None),
    "to_header": ("tokens", "header.x", None),
    "to_open": ("tokens", "open.txt", None),
    "to_stdin": ("tokens", "STDIN", "code.x"),
    # words
    "wo": ("words", "code.x", None),
    "wo_strings": ("words", "strings.txt", None),
    "wo_open": ("words", "open.txt", None),
    "wo_tick": ("words", "tick.txt", None),
    "wo_two": ("words", "dup.txt,stars.txt", None),
    "wo_stdin": ("words", "STDIN", "names.txt"),
    # unique
    "un": ("unique", "dup.txt", None),
    "un_two": ("unique", "dup.txt,dup2.txt", None),
    "un_last": ("unique", "dup2.txt", None),
    "un_stdin": ("unique", "STDIN", "dup.txt"),
    # the cursor, from a file
    "rg": ("rgcursor", "", "cursor=reads.txt"),
}
