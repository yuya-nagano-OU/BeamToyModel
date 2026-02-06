module BeamToyModel

# Write your package code here.
export hello

hello(name::AbstractString="world") = "Hello, $name!"
end

