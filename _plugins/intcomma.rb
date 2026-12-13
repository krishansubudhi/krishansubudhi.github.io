# Liquid filter: 1234567 -> "1,234,567". Used by the Bloat Index page.
module IntComma
  def intcomma(input)
    return input if input.nil?
    input.to_i.to_s.reverse.scan(/\d{1,3}/).join(",").reverse.then { |s| input.to_i.negative? ? "-#{s}" : s }
  end
end

Liquid::Template.register_filter(IntComma)
