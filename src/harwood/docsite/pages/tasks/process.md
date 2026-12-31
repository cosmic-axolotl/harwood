Runs the commands [batchred](task:batchred) wrote:

```console
$ harwood process --plan                 # what it would run
$ harwood process
$ harwood process night2.sh --ttylog night2.log
```

What the tasks say goes to `ttylog`, each after its command. If one fails the run stops there and
says which line it was. Take the lines that were done out of the file before running it again.

Each line is a task of harwood's with its parameters; empty lines and those that start with `#` are
passed over. Anything else in the file is refused before the first is run.

## Against IRAF

IRAF runs it in the background and gives the terminal back. Here it is waited for; put `&` after it
in a shell to go on.
