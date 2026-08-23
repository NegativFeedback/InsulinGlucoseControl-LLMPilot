# Code Style

SciML Style ([SciMLStyle](https://github.com/SciML/SciMLStyle)): 4-space indent, `CamelCase` types, `snake_case` functions, `SCREAMING_CASE` constants, `!` for mutating, spaces around `=` in kwargs, no tabs/trailing whitespace, docstrings on exports.

Outstanding: line-length 92 backlog (150 code + 58 comments + generated); `JuliaFormatter` not added to avoid churn. `Any`-typed `BatchRun` states are deliberate (heterogeneous).
