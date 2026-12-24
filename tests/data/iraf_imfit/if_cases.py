"""The sessions run in IRAF 2.18 and in harwood: task, input, output, parameters. `_cursor`
and `_answers` are the keys and the standard input of a fit by hand."""

BIAS = {
    "cb_average": ("colbias", "over", {"bias": "[65:80,*]", "trim": "[1:64,1:50]"}),
    "cb_median": ("colbias", "over", {"bias": "[65:80,*]", "trim": "[1:64,*]",
                                      "median": True, "order": 4}),
    "cb_cheb": ("colbias", "overr", {"bias": "[66:79,5:48]", "trim": "[3:60,2:50]",
                                     "function": "chebyshev", "order": 5}),
    "cb_leg_noreject": ("colbias", "overr", {"bias": "[66:79,*]", "function": "legendre",
                                             "order": 3, "low_reject": 0., "high_reject": 0.}),
    "cb_partial": ("colbias", "overr", {"bias": "[65:80,10:40]", "order": 2,
                                        "niterate": 3, "low_reject": 2., "high_reject": 2.}),
    "cb_spline1": ("colbias", "over", {"bias": "[65:80,*]", "function": "spline1",
                                       "order": 6}),
    "cb_onecol": ("colbias", "overr", {"bias": "[70,*]", "trim": "[1:64,*]", "order": 2}),
    "cb_step": ("colbias", "overr", {"bias": "[65:80,1:59:2]", "trim": "[1:64:2,1:49:3]",
                                     "order": 2}),
    "cb_whole": ("colbias", "over", {}),
    "cb_two": ("colbias", "over,overr", {"bias": "[65:80,*]", "trim": "[1:64,*]",
                                         "order": 3}),
    "cb_hand": ("colbias", "over,overr", {
        "bias": "[65:80,*]", "trim": "[1:64,*]",
        "_cursor": "1 1 1 :function legendre\n1 1 1 :order 4\n21 450 1 d\n1 1 1 f\n1 1 1 q\n"
                   "1 1 1 :order 2\n1 1 1 f\n1 1 1 q\n", "_answers": "yes\nyes\n"}),
    "lb_average": ("linebias", "over", {"bias": "[*,51:60]", "trim": "[1:64,1:50]"}),
    "lb_median": ("linebias", "overr", {"bias": "[*,51:60]", "median": True,
                                        "function": "chebyshev", "order": 3}),
    "lb_partial": ("linebias", "overr", {"bias": "[5:70,51:60]", "trim": "[10:64,1:50]",
                                         "order": 3}),
    "lb_oneline": ("linebias", "over", {"bias": "[*,55]", "trim": "[*,1:50]",
                                        "function": "legendre", "order": 2}),
    "lb_two_lines": ("linebias", "over", {"bias": "[*,54:55]", "median": True}),
}

CLEAN = {
    "lc_default": ("surf", "o", {}),
    "lc_int": ("surfi", "o", {"order": 3, "niterate": 3}),
    "lc_spec": ("spec", "o", {"order": 5, "niterate": 4, "low_reject": 3.,
                              "high_reject": 3., "grow": 2.}),
    "lc_cheb": ("surf", "o", {"function": "chebyshev", "order": 3, "grow": 0.}),
    "lc_low_only": ("spec", "o", {"high_reject": 0., "order": 4}),
    "lc_none": ("spec", "o", {"low_reject": 0., "high_reject": 0.}),
    "lc_sample": ("surf", "o", {"sample": "1:20 30:50", "order": 2}),
    "lc_average": ("spec", "o", {"naverage": 3, "order": 4}),
    "lc_median": ("surf", "o", {"naverage": -3, "order": 2, "sample": "1:24 28:50"}),
    "lc_section": ("surf[5:40,3:30]", "o", {"order": 2}),
    "lc_cube": ("cube", "o", {"function": "legendre", "order": 2, "low_reject": 3.,
                              "high_reject": 3.}),
    "lc_hand": ("surf", "o", {
        "_cursor": "1 1 1 :function legendre\n1 1 1 :order 3\n1 1 1 :niterate 4\n1 1 1 f\n"
                   "1 1 1 q\n", "_answers": "23\n\n"}),
}

SURFACE = {
    "is_plane": ("surf", 2, 2, {}),
    "is_const": ("surf", 1, 1, {}),
    "is_leg": ("surf", 3, 3, {"type_output": "residual"}),
    "is_leg_nocross": ("surf", 4, 3, {"cross_terms": False}),
    "is_cheb": ("surf", 4, 5, {"function": "chebyshev", "type_output": "residual"}),
    "is_cheb_nocross": ("surf", 3, 4, {"function": "chebyshev", "cross_terms": False}),
    "is_cheb_x": ("surf", 4, 1, {"function": "chebyshev"}),
    "is_cheb_y": ("surf", 1, 4, {"function": "chebyshev"}),
    "is_leg_y": ("surf", 1, 4, {}),
    "is_leg_x2": ("surf", 2, 1, {}),
    "is_leg_x": ("surf", 4, 1, {}),
    "is_leg_x_clean": ("surf", 4, 1, {"type_output": "clean", "niter": 1, "upper": 50.}),
    "is_spline3": ("surf", 3, 2, {"function": "spline3"}),
    "is_spline1": ("surf", 4, 3, {"function": "spline1", "type_output": "residual"}),
    "is_response": ("surf", 2, 2, {"type_output": "response"}),
    "is_divmin": ("surf", 2, 2, {"type_output": "response", "div_min": 600.}),
    "is_response_int": ("surfi", 2, 2, {"type_output": "response"}),
    "is_int": ("surfi", 3, 2, {"type_output": "residual"}),
    "is_reject": ("surf", 3, 2, {"niter": 5, "lower": 3., "upper": 3.}),
    "is_grow": ("surf", 3, 2, {"niter": 4, "lower": 3., "upper": 2.5, "ngrow": 2,
                               "type_output": "residual"}),
    "is_clean": ("surf", 3, 3, {"niter": 6, "upper": 3., "type_output": "clean"}),
    "is_clean_grow": ("surf", 3, 3, {"niter": 6, "upper": 4., "ngrow": 3,
                                     "type_output": "clean", "function": "chebyshev"}),
    "is_clean_spline": ("surf", 2, 2, {"niter": 3, "lower": 5., "upper": 4., "ngrow": 1,
                                       "type_output": "clean", "function": "spline3"}),
    "is_median": ("surf", 2, 2, {"xmedian": 5, "ymedian": 5}),
    "is_median_uneven": ("surf", 3, 2, {"xmedian": 7, "ymedian": 3,
                                        "type_output": "residual"}),
    "is_median_x": ("surf", 2, 3, {"xmedian": 4, "function": "chebyshev"}),
    "is_rows": ("surf", 2, 2, {"regions": "rows", "rows": "1-15,35-40"}),
    "is_columns": ("surf", 3, 2, {"regions": "columns", "columns": "x3"}),
    "is_columns_reject": ("surf", 3, 2, {"regions": "columns", "columns": "1-20 30-50x2",
                                         "niter": 4, "lower": 3., "upper": 3., "ngrow": 1,
                                         "type_output": "clean"}),
    "is_border": ("surf", 2, 2, {"regions": "border", "border": "6"}),
    "is_border_wide": ("surf", 2, 2, {"regions": "border"}),
    "is_sections": ("surf", 2, 2, {"regions": "sections", "sections": "good.dat"}),
    "is_sections_all": ("surf", 2, 2, {"regions": "sections", "sections": "whole.dat"}),
    "is_circle": ("surf", 2, 2, {"regions": "circle", "circle": "22 18 14"}),
    "is_invcircle": ("surf", 3, 2, {"regions": "invcircle", "circle": "33 28 6",
                                    "niter": 3, "upper": 3., "lower": 3.}),
    "is_invcircle_edge": ("surf", 2, 2, {"regions": "invcircle", "circle": "45 38 9"}),
    "is_median_circle": ("surf", 2, 2, {"regions": "invcircle", "circle": "33 28 6",
                                        "xmedian": 4, "ymedian": 4}),
    "is_median_columns": ("surf", 2, 2, {"regions": "columns", "columns": "1-22,31-50",
                                         "xmedian": 5, "ymedian": 5,
                                         "median_percent": 30.}),
    "is_section": ("surf[3:40,5:35]", 2, 2, {}),
    "is_singular": ("surf", 2, 2, {"regions": "columns", "columns": "25"}),
}

CASES = {name: (task, image, "o" if "," not in image else "o,o2", params)
         for name, (task, image, params) in BIAS.items()}
CASES |= {name: ("lineclean", image, output, params)
          for name, (image, output, params) in CLEAN.items()}
CASES |= {name: ("imsurfit", image, "o", {"xorder": xorder, "yorder": yorder, **params})
          for name, (image, xorder, yorder, params) in SURFACE.items()}
