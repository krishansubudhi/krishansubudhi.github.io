# Liquid filters for the Bloat Index page.
#   intcomma: 1234567 -> "1,234,567"
#   short:    1234567 -> "1.23M", 45556 -> "45.6k", 100127 -> "100k", 812 -> "812"
module IntComma
  def intcomma(input)
    return input if input.nil?
    s = input.to_i.abs.to_s.reverse.scan(/\d{1,3}/).join(",").reverse
    input.to_i.negative? ? "-#{s}" : s
  end

  def short(input)
    return input if input.nil?
    n = input.to_i
    a = n.abs
    s = if a >= 1_000_000 then format("%.2fM", a / 1e6)
        elsif a >= 100_000 then "#{(a / 1e3).round}k"
        elsif a >= 1_000 then format("%.1fk", a / 1e3)
        else a.to_s
        end
    n.negative? ? "-#{s}" : s
  end
end

Liquid::Template.register_filter(IntComma)
