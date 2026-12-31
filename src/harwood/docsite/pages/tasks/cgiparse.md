Sets the parameters of tasks from the query of a web form, `task.param=value&task.param=value`.

```example
title: The seeing and the airmass of the next sptime
run: harwood cgiparse "sptime.seeing=0.8&sptime.airmass=1.3"
```

The values stay in the `harwood.yaml` of the directory, where the next runs of each task here take them,
and `--editpar` shows them. A name that is no parameter, or a value the task would not take, is
told and left as it was.

Without a query it reads `QUERY_STRING` from the environment, where a web server puts it. `+` is
a blank and `%XX` the character with that code.
