ENTRY { order note } {} {}

FUNCTION {begin.bib}
{
  "\begin{thebibliography}{999}" write$ newline$
  "\item[]\footnotesize\textsuperscript{\ensuremath{\dagger}} Выходные данные источников с годом публикации или редакции 2025--2026 требуют финальной сверки с авторским файлом \texttt{.bib}.\par\medskip\normalsize" write$ newline$
}

FUNCTION {end.bib}
{
  "\end{thebibliography}" write$ newline$
}

FUNCTION {presort}
{
  order 'sort.key$ :=
}

FUNCTION {misc}
{
  newline$
  "\bibitem{" cite$ * "}" * write$
  newline$
  note write$
  newline$
}

FUNCTION {default.type} { misc }


READ
EXECUTE {begin.bib}
ITERATE {presort}
SORT
ITERATE {call.type$}
EXECUTE {end.bib}
