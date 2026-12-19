# XML files checked against an XML Schema (validate_xml): a schema of notes that includes a second one for the names of
# their steps, a file that follows it, one that breaks it three times and one that is not well-formed. The errors
# expected, their lines and messages, are those xmllint (libxml2 2.9.13) printed for the same files.

@testset "validate_xml: an XML file against its schema" begin
	folder = mktempdir()
	write(joinpath(folder, "notes.xsd"), """
		<?xml version="1.0" encoding="UTF-8"?>
		<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema">
			<xs:include schemaLocation="steps.xsd"/>
			<xs:element name="notes">
				<xs:complexType>
					<xs:sequence>
						<xs:element name="note" maxOccurs="unbounded">
							<xs:complexType>
								<xs:sequence>
									<xs:element name="step" type="step"/>
									<xs:element name="octave" type="xs:nonNegativeInteger"/>
								</xs:sequence>
							</xs:complexType>
						</xs:element>
					</xs:sequence>
				</xs:complexType>
			</xs:element>
		</xs:schema>
		""")
	write(joinpath(folder, "steps.xsd"), """
		<?xml version="1.0" encoding="UTF-8"?>
		<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema">
			<xs:simpleType name="step">
				<xs:restriction base="xs:string">
					<xs:enumeration value="C"/><xs:enumeration value="D"/><xs:enumeration value="E"/><xs:enumeration value="F"/>
					<xs:enumeration value="G"/><xs:enumeration value="A"/><xs:enumeration value="B"/>
				</xs:restriction>
			</xs:simpleType>
		</xs:schema>
		""")
	file(name, text) = (path = joinpath(folder, name); write(path, text); path)
	schema = joinpath(folder, "notes.xsd")
	valid = file("valid.xml", "<?xml version=\"1.0\"?>\n<notes>\n\t<note><step>C</step><octave>4</octave></note>\n" *
		"\t<note><step>G</step><octave>5</octave></note>\n</notes>\n")
	invalid = file("invalid.xml", "<?xml version=\"1.0\"?>\n<notes>\n\t<note><step>H</step><octave>4</octave></note>\n" *
		"\t<note><octave>5</octave><step>G</step></note>\n\t<note><step>E</step><octave>-1</octave></note>\n</notes>\n")
	broken = file("broken.xml", "<?xml version=\"1.0\"?>\n<notes>\n\t<note><step>C</step><octave>4</octave></note>\n")
	@test isempty(validate_xml(valid, schema))
	@test [(e.line, e.message, e.warning) for e in validate_xml(invalid, schema)] == [
		(3, "Element 'step': [facet 'enumeration'] The value 'H' is not an element of the set {'C', 'D', 'E', 'F', 'G', 'A', 'B'}.", false),
		(4, "Element 'octave': This element is not expected. Expected is ( step ).", false),
		(5, "Element 'octave': '-1' is not a valid value of the atomic type 'xs:nonNegativeInteger'.", false)]
	@test [(e.line, e.message) for e in validate_xml(broken, schema)] == [(4, "Premature end of data in tag notes line 2")]
	@test_throws ArgumentError validate_xml(joinpath(folder, "missing.xml"), schema)
end
