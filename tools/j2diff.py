For config refactors that must not change what kotekan sees, e.g.

    git show develop:config/chord_pathfinder.j2 > /tmp/old/chord_pathfinder.j2
    PYTHONPATH=python tools/j2diff.py /tmp/old/chord_pathfinder.j2 config/chord/pathfinder.j2

 (the old file goes in its own directory so its includes, if any, resolve there).